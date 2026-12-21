"""The fork's weight files: weights-only .safetensors with a describing header, loaded strictly.

Header (safetensors metadata, all strings):
    format          corridorkey_respill_checkpoint      format_version  1
    arch            ck2 | gf                            size            the square size it was trained at
    head            ck2-analytic (upstream's alpha + despill heads, plus N / G heads)
                    gf-analytic2 (GreenFormer's FG head predicting N, G and A)
    refiner         JSON: the full-resolution refiner's layout, or null
    model_config    JSON, CK2: upstream's CorridorKeyV3 arguments
    gf_config       JSON, GreenFormer: encoder name, image size, refiner on / off
    source_run, source_file, source_epoch, train_defaults (JSON: window length, hint qualities)
Upstream's own runtime files (format corridorkey_v2_runtime_checkpoint) are the stock weights. Pickled .pt / .pth
files are never opened by the fork; tools/convert_checkpoint.py turns training checkpoints into this format.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

FORMAT = "corridorkey_respill_checkpoint"
FORMAT_VERSION = "1"
UPSTREAM_FORMAT = "corridorkey_v2_runtime_checkpoint"
HEADS = {"ck2": "ck2-analytic", "gf": "gf-analytic2"}


class WeightsError(RuntimeError):
    pass


def read_header(path) -> dict:
    path = Path(path)
    if path.suffix != ".safetensors":
        raise WeightsError(f"{path}: only .safetensors weights are loaded (pickled .pt / .pth files are never "
                           f"opened); convert a training checkpoint with tools/convert_checkpoint.py")
    if not path.is_file():
        raise WeightsError(f"{path}: weights file not found")
    from safetensors import safe_open
    try:
        with safe_open(str(path), framework="pt") as f:
            return dict(f.metadata() or {})
    except Exception as e:  # a truncated or damaged file (an interrupted copy or download)
        raise WeightsError(f"{path}: not a readable .safetensors file, probably incomplete or damaged ({e})") from e


def describe(path) -> dict:
    """The header, decoded: {'kind': 'stock' | 'respill', 'arch', 'size', 'head', 'refiner', ...}."""
    h = read_header(path)
    fmt = h.get("format")
    if fmt == UPSTREAM_FORMAT:
        return {"kind": "stock", "arch": "ck2", "size": None, "head": "upstream", "refiner": None,
                "model_config": json.loads(h.get("model_config", "{}")),
                "metadata": json.loads(h.get("metadata", "{}"))}
    if fmt != FORMAT:
        raise WeightsError(f"{path}: not a CorridorKey weights file (format {fmt!r})")
    if h.get("format_version") != FORMAT_VERSION:
        raise WeightsError(f"{path}: format version {h.get('format_version')!r}, this fork reads {FORMAT_VERSION}")
    arch = h.get("arch")
    if arch not in HEADS:
        raise WeightsError(f"{path}: unknown architecture {arch!r}")
    if h.get("head") != HEADS[arch]:
        raise WeightsError(f"{path}: head type {h.get('head')!r}; this fork runs {HEADS[arch]!r} for {arch}")
    d = {"kind": "respill", "arch": arch, "size": int(h["size"]), "head": h["head"],
         "refiner": json.loads(h.get("refiner", "null"))}
    for key in ("model_config", "gf_config", "train_defaults"):
        if key in h:
            d[key] = json.loads(h[key])
    for key in ("source_run", "source_file", "source_epoch"):
        d[key] = h.get(key)
    return d


def load_tensors(path) -> dict:
    from safetensors.torch import load_file
    return load_file(str(path), device="cpu")


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def cache_dir() -> Path:
    """Where the fork keeps its cache: $CORRIDORKEY_CACHE_DIR, else $XDG_CACHE_HOME/corridorkey_respill, else
    ~/.cache/corridorkey_respill."""
    import os
    if os.environ.get("CORRIDORKEY_CACHE_DIR"):
        return Path(os.environ["CORRIDORKEY_CACHE_DIR"])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "corridorkey_respill"


def _change_time_ns(path: Path, st) -> int | None:
    """When the file's content or metadata last changed. POSIX: st_ctime. On Windows st_ctime is the creation time,
    which a rewrite in place does not move, so NTFS's own ChangeTime is read instead; None if it cannot be read
    (the cache is then not used)."""
    import os
    if os.name != "nt":
        return st.st_ctime_ns
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes

        class FILE_BASIC_INFO(ctypes.Structure):
            _fields_ = [("CreationTime", ctypes.c_int64), ("LastAccessTime", ctypes.c_int64),
                        ("LastWriteTime", ctypes.c_int64), ("ChangeTime", ctypes.c_int64),
                        ("FileAttributes", wintypes.DWORD)]
        get_info = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
        get_info.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        info = FILE_BASIC_INFO()
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            ok = get_info(msvcrt.get_osfhandle(fd), 0, ctypes.byref(info), ctypes.sizeof(info))  # 0: FileBasicInfo
        finally:
            os.close(fd)
        return info.ChangeTime * 100 if ok else None                                      # 100 ns units
    except (OSError, ImportError, AttributeError):
        return None


def _file_state(path: Path) -> dict:
    st = path.stat()   # follows symlinks: the state of the file actually read
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "ctime_ns": _change_time_ns(path, st),
            "inode": st.st_ino, "device": st.st_dev}


def sha256_cached(path) -> tuple[str, bool]:
    """(sha256 of the file, whether it came from the cache). A cached checksum is reused only while the file has the
    same size, modification time, change time, inode and device; anything else (rewritten, touched, replaced, its
    modification time restored with cp -p) hashes it again. A missing, corrupt or unwritable cache only costs the
    hashing: the check itself is never skipped."""
    import os
    real = Path(os.path.realpath(path))
    state = _file_state(real)
    cache_file = cache_dir() / "checksums.json"
    try:
        entries = json.loads(cache_file.read_text())
        if not isinstance(entries, dict):
            entries = {}
    except (OSError, ValueError):
        entries = {}
    usable = state["ctime_ns"] is not None   # without a change time a rewrite could go unnoticed: always hash
    hit = entries.get(str(real))
    if (usable and isinstance(hit, dict) and all(hit.get(k) == v for k, v in state.items())
            and isinstance(hit.get("sha256"), str)):
        return hit["sha256"], True
    digest = sha256_file(real)
    if usable and _file_state(real) == state:    # unchanged while it was hashed: safe to remember
        entries[str(real)] = dict(state, sha256=digest)
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(entries, indent=1))
            os.replace(tmp, cache_file)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except (OSError, UnboundLocalError):
                pass
    return digest, False


def check_keys(expected, got, what: str) -> None:
    """Strict: any missing or unexpected tensor is an error."""
    expected, got = set(expected), set(got)
    missing, unexpected = sorted(expected - got), sorted(got - expected)
    if missing or unexpected:
        raise WeightsError(f"{what} does not match the model: {len(missing)} missing {missing[:6]}, "
                           f"{len(unexpected)} unexpected {unexpected[:6]}")
