"""Source-owned, flat outputs with recoverable publication.

Completed outputs are ordinary files/directories. A temporary journal protects
the previous render against process interruption during multi-output replacement.
"""
from __future__ import annotations

from contextlib import contextmanager
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid
import sys

JOURNAL_FILE = ".publication.json"
LEASE_FILE = ".lease"

OWNER_FILE = ".corridorkey-source.json"
LOCK_FILE = ".corridorkey.lock"
TAKES_DIR = ".corridorkey-takes"
TAKE_FILE = "take.json"
GENERATIONS_DIR = ".corridorkey-renders"
GENERATION_PREFIXES = {"renders", GENERATIONS_DIR}
OUTPUT_SUFFIXES = {"alpha": "alpha", "fg": "fg", "cutout": "cutout",
                   "checker": "checker"}


class OutputSnapshot(dict):
    """Captured metadata and revisions; flat paths may later be replaced."""
    def __init__(self, paths: dict, metadata: dict, entries: dict | None = None):
        super().__init__(paths)
        self.metadata = metadata
        self.entries = entries if entries is not None else metadata.get("outputs", {})


def source_identity(source: str | os.PathLike) -> dict:
    canonical = os.path.normcase(str(Path(source).resolve()))
    return {"id": hashlib.sha256(os.fsencode(canonical)).hexdigest(), "path": canonical}


def read_manifest(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def contained_path(root: Path, relative: str) -> Path:
    """Resolve a manifest path without accepting traversal or escaping links."""
    if not isinstance(relative, str) or not relative:
        raise ValueError("Missing output path")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Output path must stay inside its output directory")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()) or resolved == root.resolve():
        raise ValueError("Output path escapes its output directory")
    return root / path


@contextmanager
def output_lock(root: Path, *, read_only: bool = False):
    if not read_only:
        root.mkdir(parents=True, exist_ok=True)
    mode = "rb" if read_only and os.name != "nt" else "a+b"
    with (root / LOCK_FILE).open(mode) as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            lock.write(b"\0")
            lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def atomic_json(path: Path, value: dict) -> None:
    fd, name = tempfile.mkstemp(prefix=path.name + ".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def owns_output_dir(root: Path, source: str | os.PathLike) -> bool:
    return read_manifest(root / OWNER_FILE).get("id") == source_identity(source)["id"]


def default_output_dir(source: str | os.PathLike, *, parent: Path, display_name: str) -> Path:
    legacy = Path(parent) / f"out_{display_name}"
    if owns_output_dir(legacy, source):
        return legacy
    return Path(parent) / f"out_{display_name}_{source_identity(source)['id'][:12]}"


def validate_destination(root: Path, source: str | os.PathLike) -> None:
    """Read-only preflight; ownership is checked again while claiming/committing."""
    root = Path(root)
    if not root.exists():
        return
    if not root.is_dir():
        raise ValueError(f"Output directory is not a folder: {root}")
    owner = read_manifest(root / OWNER_FILE)
    if owner.get("id") == source_identity(source)["id"]:
        return
    if owner or (root / OWNER_FILE).exists():
        raise ValueError(f"Output directory belongs to another source: {root}")
    if any(p.name != LOCK_FILE for p in root.iterdir()):
        raise ValueError(f"Output directory contains unowned results: {root}. "
                         "Choose a new output directory; existing results remain readable.")


def prepare_output_dir(root: Path, source: str | os.PathLike) -> None:
    """Claim an empty directory, or verify its existing source ownership."""
    root = Path(root)
    identity = source_identity(source)
    with output_lock(root):
        validate_destination(root, source)
        _recover_publications_locked(root)
        if not (root / OWNER_FILE).exists():
            atomic_json(root / OWNER_FILE, identity)


def merge_manifest(path: Path, manifest: dict) -> None:
    """Serialize read/merge/replace so concurrent subset renders keep entries."""
    with output_lock(path.parent):
        _recover_publications_locked(path.parent)
        _merge_manifest_locked(path, manifest)


def _merge_manifest_locked(path: Path, manifest: dict) -> dict:
    if "source" in manifest:
        owner = read_manifest(path.parent / OWNER_FILE)
        if owner.get("id") != manifest["source"].get("id"):
            raise ValueError("Output ownership changed before publication")
    merged = _merged_manifest(read_manifest(path), manifest)
    atomic_json(path, merged)
    return merged


def _merged_manifest(old: dict, manifest: dict) -> dict:
    merged = dict(manifest)
    outputs = old.get("outputs", {})
    outputs = dict(outputs) if isinstance(outputs, dict) else {}
    for key, entry in outputs.items():
        if isinstance(entry, dict) and "native_fps" not in entry and "native_fps" in old:
            outputs[key] = dict(entry, native_fps=old["native_fps"])
    outputs.update(manifest.get("outputs", {}))
    merged["outputs"] = outputs
    return merged


def _managed_link(root: Path, path: Path) -> bool:
    """Recognize only links into our own committed generation storage."""
    if not path.is_symlink():
        return False
    try:
        target = os.readlink(path)
        contained_path(root, target)
        return len(Path(target).parts) == 3 and Path(target).parts[0] in GENERATION_PREFIXES
    except (ValueError, OSError):
        return False


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _output_name(name: str, clip_name: str) -> str:
    if (not isinstance(name, str) or Path(name).name != name or "\\" in name
            or not name.startswith(clip_name + "_")
            or not (name.endswith("_exr") or Path(name).suffix in (".mov", ".mp4"))):
        raise ValueError("Invalid flat output name")
    return name


def _discard_stage(stage: Path) -> None:
    # Retain the journal until backups have been retired. The next operation
    # must finish cleanup before another manifest transaction can be committed.
    backup = stage / ".previous"
    if backup.exists():
        shutil.rmtree(backup)
    shutil.rmtree(stage)
    try:
        stage.parent.rmdir()
    except OSError:
        pass  # Other renderers may still be staging outputs.


def _lock_stage_lease(stream, *, blocking: bool) -> bool:
    """Acquire an advisory lease, returning False if another renderer owns it."""
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
            msvcrt.locking(stream.fileno(), mode, 1)
        else:
            import fcntl
            mode = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            fcntl.flock(stream.fileno(), mode)
        return True
    except OSError:
        return False


def _unlock_stage_lease(stream) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _recover_orphan_stage_locked(stage: Path) -> None:
    """Reclaim a known managed stage only when its process lease is free.

    Stages without a lease belong to older code or have unknown provenance and
    are deliberately left alone. Active renders hold the lease for their full
    lifetime, including before they write a publication journal.
    """
    lease = stage / LEASE_FILE
    try:
        if lease.is_symlink() or not lease.is_file():
            return
        with lease.open("r+b") as stream:
            if not _lock_stage_lease(stream, blocking=False):
                return
            _unlock_stage_lease(stream)
        _discard_stage(stage)
    except OSError:
        # Recovery must not guess that an unreadable lease is abandoned.
        return


def _recover_stage_locked(root: Path, stage: Path) -> None:
    # Validate the entire recovery tree before touching any output. In
    # particular, never follow a substituted backup directory outside the root.
    if (stage.is_symlink() or not stage.is_dir() or stage.parent.is_symlink()
            or (stage / JOURNAL_FILE).is_symlink()
            or not (stage / JOURNAL_FILE).is_file()
            or (stage / ".previous").is_symlink()
            or (_exists(stage / ".previous") and not (stage / ".previous").is_dir())):
        raise ValueError("Unsafe output publication recovery tree")
    contained_path(root, str(stage.relative_to(root)))
    journal = read_manifest(stage / JOURNAL_FILE)
    clip_name = journal.get("clip")
    items = journal.get("items")
    if (not isinstance(clip_name, str) or Path(clip_name).name != clip_name
            or "\\" in clip_name or not clip_name
            or journal.get("transaction") != stage.name or not isinstance(items, list) or not items):
        raise ValueError(f"Invalid output publication journal: {stage}")
    owner = read_manifest(root / OWNER_FILE)
    if not owner.get("id") or journal.get("source") != owner["id"]:
        raise ValueError("Publication journal does not match output ownership")
    names = set()
    for item in items:
        if (not isinstance(item, dict) or type(item.get("old")) is not bool
                or type(item.get("install")) is not bool):
            raise ValueError("Invalid output publication operation")
        name = _output_name(item.get("name"), clip_name)
        if name in names:
            raise ValueError("Duplicate output publication operation")
        names.add(name)
    manifest = read_manifest(root / f"{clip_name}_color.json")
    if (manifest.get("transaction") not in (stage.name, journal.get("previous_transaction"))
            or (manifest and manifest.get("source", {}).get("id") != owner["id"])):
        raise ValueError("Publication journal does not match the output manifest")
    if manifest.get("transaction") != stage.name:
        # Roll back idempotently, including interruption midway through rollback.
        for item in reversed(items):
            name = item["name"]
            dest, staged, backup = root / name, stage / name, stage / ".previous" / name
            if item["install"] and not _exists(staged) and _exists(dest):
                # Installed new output. Move it out of the way before restoring
                # an old nonempty EXR directory (replace cannot overwrite one).
                # If old existed but backup is gone, it was already restored.
                if not item["old"] or _exists(backup):
                    os.replace(dest, staged)
            if _exists(backup):
                os.replace(backup, dest)
    _discard_stage(stage)


def _recover_publications_locked(root: Path) -> None:
    staging = root / ".staging"
    if not staging.exists():
        return
    contained_path(root, ".staging")
    if staging.is_symlink() or not staging.is_dir():
        raise ValueError("Unsafe output staging directory")
    for stage in sorted(staging.iterdir()):
        if (stage / JOURNAL_FILE).exists():
            if stage.is_symlink() or not stage.is_dir():
                raise ValueError("Unsafe output staging directory")
            _recover_stage_locked(root, stage)
        elif not stage.is_symlink() and stage.is_dir():
            _recover_orphan_stage_locked(stage)


class StaleOutputError(OSError):
    """A viewer's captured metadata no longer describes the flat output."""


@contextmanager
def output_read_guard(root: Path, clip_name: str, key: str, revision: str):
    """Pin a flat output during decoding, including failed publication rollback."""
    root = Path(root)
    with output_lock(root, read_only=True):
        _recover_publications_locked(root)
        metadata = read_manifest(root / f"{clip_name}_color.json")
        entries = metadata.get("outputs", {})
        entry = entries.get(key) if isinstance(entries, dict) else None
        if not isinstance(entry, dict) or entry.get("revision") != revision:
            raise StaleOutputError("Output was replaced; reselect the clip to refresh its preview.")
        yield entry


def validate_output_revision(root: Path, clip_name: str, key: str, revision: str) -> None:
    with output_read_guard(root, clip_name, key, revision):
        pass


class OutputTransaction:
    def __init__(self, root: Path, source: str | os.PathLike, clip_name: str,
                 keep_takes: int = 0):
        if not clip_name or Path(clip_name).name != clip_name or "\\" in clip_name:
            raise ValueError("Invalid clip name")
        self.root = Path(root).resolve()
        self.source = source_identity(source)
        self.clip_name = clip_name
        self.keep_takes = max(0, int(keep_takes or 0))
        self._exclude_takes: set[str] = set()
        try:
            stat = Path(source).stat()
            self.source_stat = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        except OSError:
            self.source_stat = None
        prepare_output_dir(self.root, source)
        self.manifest_path = self.root / f"{clip_name}_color.json"
        self.token = uuid.uuid4().hex
        self.stage = contained_path(self.root, f".staging/{self.token}")
        self._stage_lease = None
        # Recovery must never see a newly-created stage between mkdir and
        # acquiring its lease: it takes this same root lock before reclamation.
        with output_lock(self.root):
            _recover_publications_locked(self.root)
            self.stage.mkdir(parents=True)
            try:
                stream = (self.stage / LEASE_FILE).open("a+b")
                if not _lock_stage_lease(stream, blocking=True):
                    stream.close()
                    raise OSError("Could not lock output staging lease")
                self._stage_lease = stream
            except BaseException:
                if self.stage.exists():
                    _discard_stage(self.stage)
                raise
        self.committed = False

    def _release_stage_lease(self) -> None:
        stream, self._stage_lease = self._stage_lease, None
        if stream is not None:
            _unlock_stage_lease(stream)
            stream.close()

    def commit(self, manifest: dict, expected_frames: int) -> dict:
        entries = manifest.get("outputs", {})
        if not entries:
            raise ValueError("No outputs were rendered")
        published = dict(manifest, schema_version=3, source=self.source, transaction=self.token,
                          published_at=time.time())
        published["outputs"] = {}
        names = set()
        for key, entry in entries.items():
            if key not in OUTPUT_SUFFIXES:
                raise ValueError("Unknown output kind")
            name = _output_name(entry["path"], self.clip_name)
            if name in names:
                raise ValueError("Duplicate rendered output filename")
            names.add(name)
            path = contained_path(self.stage, name)
            if path.is_symlink():
                raise ValueError("Rendered outputs must be ordinary files/directories")
            if path.is_dir():
                count = len(list(path.glob("*.exr")))
                if count != expected_frames:
                    raise RuntimeError(f"Incomplete {key} output: {count}/{expected_frames} frames")
            elif not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Missing or empty {key} output: {path}")
            published["outputs"][key] = dict(
                entry, path=name, revision=self.token,
                frame_count=expected_frames, source_stat=self.source_stat)
            published["outputs"][key].pop("public_path", None)
        with output_lock(self.root):
            _recover_publications_locked(self.root)
            if read_manifest(self.root / OWNER_FILE).get("id") != self.source["id"]:
                raise ValueError("Output ownership changed before publication")
            previous = read_manifest(self.manifest_path)
            try:
                previous_mtime = self.manifest_path.stat().st_mtime
            except OSError:
                previous_mtime = None
            old_entries = previous.get("outputs", {})
            old_entries = old_entries if isinstance(old_entries, dict) else {}
            owned = set()
            for key in entries:
                old = old_entries.get(key, {})
                if not isinstance(old, dict):
                    continue
                old_path = old.get("path")
                if isinstance(old_path, str) and len(Path(old_path).parts) == 1:
                    name = _output_name(old_path, self.clip_name)
                    dest = self.root / name
                    if not dest.is_symlink():
                        owned.add(name)
                alias = old.get("public_path")
                if isinstance(alias, str):
                    name = _output_name(alias, self.clip_name)
                    dest = self.root / name
                    if _managed_link(self.root, dest) and os.readlink(dest) == old_path:
                        owned.add(name)
            for name in names:
                if _exists(self.root / name) and name not in owned:
                    raise FileExistsError(f"Keeping existing user file: {self.root / name}")
            items = [{"name": name, "old": _exists(self.root / name), "install": name in names}
                     for name in sorted(names | {n for n in owned if _exists(self.root / n)})]
            journal = {"transaction": self.token, "clip": self.clip_name, "items": items,
                       "source": self.source["id"], "previous_transaction": previous.get("transaction")}
            (self.stage / ".previous").mkdir()
            atomic_json(self.stage / JOURNAL_FILE, journal)
            try:
                for item in items:
                    name = item["name"]
                    if item["old"]:
                        os.replace(self.root / name, self.stage / ".previous" / name)
                    if item["install"]:
                        os.replace(self.stage / name, self.root / name)
                _merge_manifest_locked(self.manifest_path, published)
                self.committed = True
                if self.keep_takes > 0:
                    self._archive_take(previous, previous_mtime, items)
            except BaseException:
                self._release_stage_lease()
                _recover_stage_locked(self.root, self.stage)
                raise
            self._release_stage_lease()
            try:
                _recover_stage_locked(self.root, self.stage)
            except OSError as exc:
                # The render is committed. Keep the journal for the next reader
                # or commit to retry cleanup before replacing its commit marker.
                try:
                    print(f"[WARNING] Render saved; temporary backup cleanup pending: {exc}", file=sys.stderr)
                except (OSError, ValueError):
                    pass
        return published

    def _archive_take(self, previous: dict, previous_mtime, items: list) -> None:
        """Keep the replaced render as a take. Best effort: never raises."""
        incomplete_take = None
        try:
            prev_token = previous.get("transaction")
            old_entries = previous.get("outputs")
            backup = self.stage / ".previous"
            if (not isinstance(prev_token, str) or not prev_token or Path(prev_token).name != prev_token
                    or not isinstance(old_entries, dict) or backup.is_symlink() or not backup.is_dir()):
                return
            backed_up = {i["name"] for i in items if i["old"] and _exists(backup / i["name"])}
            kept = {k: dict(e) for k, e in old_entries.items()
                    if isinstance(e, dict) and e.get("path") in backed_up and k in OUTPUT_SUFFIXES}
            if not kept:
                return
            moved_names = sorted({e["path"] for e in kept.values()})
            takes = self.root / TAKES_DIR
            take_dir = takes / prev_token
            if takes.is_symlink() or _exists(take_dir):
                return
            take_dir.mkdir(parents=True)
            incomplete_take = take_dir
            for name in moved_names:
                os.replace(backup / name, take_dir / name)
            created = previous.get("published_at")
            if not isinstance(created, (int, float)):
                created = previous_mtime if previous_mtime is not None else time.time()
            meta = {k: v for k, v in previous.items()
                    if k not in ("outputs", "source", "transaction", "schema_version")}
            atomic_json(take_dir / TAKE_FILE, {
                "id": prev_token, "clip": self.clip_name, "source": self.source["id"],
                "created": created, "outputs": kept, "metadata": meta})
            incomplete_take = None  # A valid take survives a pruning failure.
            _prune_takes_locked(self.root, self.clip_name, self.source["id"], self.keep_takes,
                                exclude=self._exclude_takes)
        except Exception as exc:  # The new render is committed; fall back to deleting the backup.
            if incomplete_take is not None:
                # Files already moved out of .previous are no longer covered
                # by stage cleanup. Do not leave an invisible, unprunable take.
                shutil.rmtree(incomplete_take, ignore_errors=True)
            try:
                print(f"[WARNING] Could not keep previous take: {exc}", file=sys.stderr)
            except (OSError, ValueError):
                pass

    def abort(self) -> None:
        with output_lock(self.root):
            self._release_stage_lease()
            if (self.stage / JOURNAL_FILE).exists():
                _recover_stage_locked(self.root, self.stage)
            elif self.stage.exists():
                _discard_stage(self.stage)


def read_outputs(root: Path, source: str | os.PathLike, clip_name: str) -> dict[str, Path]:
    """Find committed outputs, retaining read support for unowned flat renders."""
    root = Path(root)
    if not root.is_dir():
        return {}
    owner = read_manifest(root / OWNER_FILE)
    if not (root / OWNER_FILE).exists():
        # Legacy discovery stays read-only; never execute unowned journals.
        return _read_outputs_locked(root, source, clip_name)
    if owner.get("id") != source_identity(source)["id"]:
        return {}
    with output_lock(root, read_only=True):
        _recover_publications_locked(root)
        return _read_outputs_locked(root, source, clip_name)


def _read_outputs_locked(root: Path, source: str | os.PathLike, clip_name: str) -> dict[str, Path]:
    owner = read_manifest(root / OWNER_FILE)
    if (root / OWNER_FILE).exists() and owner.get("id") != source_identity(source)["id"]:
        return {}
    metadata = read_manifest(root / f"{clip_name}_color.json")
    entries = metadata.get("outputs", {})
    entries = entries if isinstance(entries, dict) else {}
    found = {}
    if owner or metadata.get("schema_version") in (2, 3):
        # Once a directory uses transactions, broken/missing metadata must not
        # expose uncommitted files through a fallback mtime/glob scan.
        saved_source = metadata.get("source")
        if (not owner.get("id") or metadata.get("schema_version") not in (2, 3)
                or not isinstance(saved_source, dict) or saved_source.get("id") != owner["id"]):
            return {}
        for key, entry in entries.items():
            if key not in OUTPUT_SUFFIXES or not isinstance(entry, dict):
                continue
            try:
                path = contained_path(root, entry.get("path"))
                parts = Path(entry["path"]).parts
                if len(parts) == 1 and metadata.get("schema_version") == 3:
                    _output_name(entry["path"], clip_name)
                    if path.is_symlink() or not entry.get("revision"):
                        continue
                elif len(parts) != 3 or parts[0] not in GENERATION_PREFIXES:
                    continue
                if path.exists():
                    found[key] = path
            except (ValueError, OSError, IndexError):
                continue
        return OutputSnapshot(found, metadata, {key: entries[key] for key in found})
    stem = glob.escape(clip_name)
    for key, suffix in OUTPUT_SUFFIXES.items():
        patterns = (suffix, "checker_comp_despill*") if key == "checker" else (suffix,)
        candidates = [p for pattern in patterns for p in root.glob(f"{stem}_{pattern}.*")
                      if p.suffix.lower() in (".mp4", ".mov")]
        candidates += [p for pattern in patterns for p in root.glob(f"{stem}_{pattern}_exr") if p.is_dir()]
        candidates = [p for p in candidates if p.resolve().is_relative_to(root.resolve())]
        if candidates:
            entry = entries.get(key, {})
            recorded = entry.get("path") if isinstance(entry, dict) else None
            completed = next((p for p in candidates if p.name == recorded), None)
            found[key] = completed or max(candidates, key=lambda p: p.stat().st_mtime)
    matched = {}
    for key, path in found.items():
        entry = entries.get(key)
        if isinstance(entry, dict) and entry.get("path", path.name) == path.name:
            matched[key] = entry
    return OutputSnapshot(found, metadata, matched)


def output_metadata(clip_name: str, outputs: dict[str, Path],
                    output_root: Path | None = None) -> tuple[dict, dict]:
    """Match profiles/FPS to actual paths, for legacy and generation outputs."""
    if isinstance(outputs, OutputSnapshot):
        return outputs.metadata, outputs.entries
    matched = {}
    global_metadata = {}
    for key, path in outputs.items():
        parent = path.parent
        roots = [output_root] if output_root is not None else [parent]
        if output_root is None and parent.parent.name in GENERATION_PREFIXES:
            roots.insert(0, parent.parent.parent)
        for root in roots:
            metadata = read_manifest(root / f"{clip_name}_color.json")
            entries = metadata.get("outputs", {})
            entry = entries.get(key) if isinstance(entries, dict) else None
            if not isinstance(entry, dict):
                continue
            try:
                recorded = contained_path(root, entry.get("path", path.name))
                if recorded.resolve() != path.resolve():
                    continue
            except (ValueError, OSError):
                continue
            matched[key] = entry
            global_metadata = metadata
            break
    return global_metadata, matched


def _take_dirs(root: Path):
    takes = Path(root) / TAKES_DIR
    if takes.is_symlink() or not takes.is_dir():
        return []
    return [p for p in sorted(takes.iterdir()) if p.is_dir() and not p.is_symlink()]


def _load_takes_locked(root: Path, source_id: str, clip_name: str) -> list[dict]:
    found = []
    for directory in _take_dirs(root):
        info = read_manifest(directory / TAKE_FILE)
        if (info.get("clip") != clip_name or info.get("source") != source_id
                or info.get("id") != directory.name or not isinstance(info.get("outputs"), dict)):
            continue
        outputs = {}
        for key, entry in info["outputs"].items():
            try:
                path = contained_path(directory, entry.get("path"))
                _output_name(entry["path"], clip_name)
                if key in OUTPUT_SUFFIXES and not path.is_symlink() and path.exists():
                    outputs[key] = path
            except (ValueError, OSError, AttributeError, KeyError):
                continue
        if not outputs:
            continue
        created = info.get("created")
        found.append({"id": directory.name,
                      "created": float(created) if isinstance(created, (int, float)) else 0.0,
                      "outputs": outputs,
                      "entries": {k: v for k, v in info["outputs"].items() if k in outputs},
                      "metadata": info.get("metadata") if isinstance(info.get("metadata"), dict) else {}})
    found.sort(key=lambda t: (t["created"], t["id"]), reverse=True)
    return found


def _prune_takes_locked(root: Path, clip_name: str, source_id: str, keep: int,
                        exclude: set[str] = frozenset()) -> None:
    takes = [t for t in _load_takes_locked(root, source_id, clip_name) if t["id"] not in exclude]
    for take in takes[max(0, keep):]:
        shutil.rmtree(Path(root) / TAKES_DIR / take["id"], ignore_errors=True)


def list_takes(root: Path, source: str | os.PathLike, clip_name: str) -> list[dict]:
    """Previous renders of a clip, newest first. Read-only; never exposes other sources."""
    root = Path(root)
    if not (root / TAKES_DIR).is_dir() or not (root / OWNER_FILE).exists():
        return []
    source_id = source_identity(source)["id"]
    if read_manifest(root / OWNER_FILE).get("id") != source_id:
        return []
    try:
        with output_lock(root, read_only=True):
            return _load_takes_locked(root, source_id, clip_name)
    except OSError:
        return []


def _link_or_copy(src, dst) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def restore_take(root: Path, source: str | os.PathLike, clip_name: str, take_id: str,
                 keep_takes: int = 0) -> dict:
    """Publish a take as the current output; the current render becomes a take if keep_takes > 0."""
    root = Path(root)
    source_id = source_identity(source)["id"]
    if not isinstance(take_id, str) or Path(take_id).name != take_id or not take_id:
        raise ValueError("Invalid take id")
    with output_lock(root, read_only=True):
        if read_manifest(root / OWNER_FILE).get("id") != source_id:
            raise ValueError("Output directory belongs to another source")
        take = next((t for t in _load_takes_locked(root, source_id, clip_name)
                     if t["id"] == take_id), None)
    if take is None:
        raise ValueError(f"Take not found: {take_id}")
    tx = OutputTransaction(root, source, clip_name, keep_takes)
    tx._exclude_takes.add(take_id)
    try:
        counts = []
        for key, path in take["outputs"].items():
            if path.is_dir():
                shutil.copytree(path, tx.stage / path.name, copy_function=_link_or_copy)
            else:
                _link_or_copy(path, tx.stage / path.name)
            counts.append(int(take["entries"][key].get("frame_count") or 0))
        expected = max(counts) if counts else 0
        if expected <= 0:
            expected = max((len(list(p.glob("*.exr"))) for p in take["outputs"].values() if p.is_dir()),
                           default=1)
        manifest = {k: v for k, v in take["metadata"].items()
                    if k not in ("published_at", "outputs")}
        manifest["outputs"] = {k: dict(take["entries"][k]) for k in take["outputs"]}
        published = tx.commit(manifest, expected)
    except BaseException:
        tx.abort()
        raise
    with output_lock(root):
        shutil.rmtree(root / TAKES_DIR / take_id, ignore_errors=True)
        try:
            (root / TAKES_DIR).rmdir()
        except OSError:
            pass
    return published
