"""The checksum cache of registry.verify: reused only while the file is provably unchanged (CPU, temporary files)."""
import json
import os
import time

import pytest
import torch

from corridorkey_respill import registry as R
from corridorkey_respill import weights as W


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CORRIDORKEY_CACHE_DIR", str(tmp_path / "cache"))
    calls = []
    real = W.sha256_file
    monkeypatch.setattr(W, "sha256_file", lambda p: calls.append(p) or real(p))
    f = tmp_path / "m.safetensors"
    from safetensors.torch import save_file
    save_file({"refiner.final.weight": torch.zeros(2, 2)}, str(f),
              metadata={"format": W.FORMAT, "format_version": W.FORMAT_VERSION, "arch": "gf", "size": "1024",
                        "head": W.HEADS["gf"], "refiner": "null"})
    entry = R.ModelEntry(id="t", arch="gf", size=1024, file=f, kind="respill", sha256=real(f))
    return entry, calls, tmp_path


def test_second_verify_uses_the_cache(env):
    entry, calls, tmp = env
    R.verify(entry)
    R.verify(entry)
    assert len(calls) == 1
    cached = json.loads((tmp / "cache" / "checksums.json").read_text())
    assert cached[str(entry.file.resolve())]["sha256"] == entry.sha256


def test_changed_file_is_hashed_again_and_refused(env):
    entry, calls, _ = env
    R.verify(entry)
    st = entry.file.stat()
    data = bytearray(entry.file.read_bytes())
    data[-1] ^= 0xFF                                       # same size, different content
    time.sleep(0.01)
    entry.file.write_bytes(bytes(data))
    os.utime(entry.file, ns=(st.st_atime_ns, st.st_mtime_ns))   # modification time restored, as cp -p would
    with pytest.raises(W.WeightsError, match="checksum mismatch"):
        R.verify(entry)
    assert len(calls) == 2


def test_touched_or_replaced_file_is_hashed_again(env):
    entry, calls, tmp = env
    R.verify(entry)
    os.utime(entry.file)                                   # touch
    R.verify(entry)
    copy = tmp / "copy"
    copy.write_bytes(entry.file.read_bytes())
    os.replace(copy, entry.file)                           # replaced by an identical file: new inode
    R.verify(entry)
    assert len(calls) == 3


def test_bad_or_unwritable_cache_still_checks(env, monkeypatch):
    entry, calls, tmp = env
    (tmp / "cache").mkdir()
    (tmp / "cache" / "checksums.json").write_text("{not json")
    R.verify(entry)                                        # corrupt cache: hashed, cache rewritten
    (tmp / "cache" / "checksums.json").write_text("[]")
    R.verify(entry)                                        # not a mapping: hashed, cache rewritten
    assert len(calls) == 2
    blocker = tmp / "blocker"
    blocker.write_text("")                                 # the cache folder's path is a file: nothing can be
    monkeypatch.setenv("CORRIDORKEY_CACHE_DIR", str(blocker))   # read or written there (chmod does not do this
    R.verify(entry)                                        # on Windows); hashed, no crash
    R.verify(entry)
    assert len(calls) == 4


def test_no_change_time_means_no_cache(env, monkeypatch):
    entry, calls, tmp = env
    monkeypatch.setattr(W, "_change_time_ns", lambda path, st: None)
    R.verify(entry)
    R.verify(entry)                                        # without a change time a rewrite could go unnoticed
    assert len(calls) == 2 and not (tmp / "cache" / "checksums.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="NTFS change time")
def test_windows_change_time_is_read_and_moves_on_rewrite(env):
    entry, _calls, _ = env
    st = entry.file.stat()
    before = W._change_time_ns(entry.file, st)
    assert isinstance(before, int)                         # read, not the always-hash fallback
    time.sleep(0.05)
    entry.file.write_bytes(entry.file.read_bytes())        # rewritten in place, same size
    os.utime(entry.file, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert W._change_time_ns(entry.file, entry.file.stat()) != before


def test_wrong_registry_checksum_is_refused_even_when_cached(env):
    entry, _calls, _ = env
    R.verify(entry)
    entry.sha256 = "0" * 64
    with pytest.raises(W.WeightsError, match="checksum mismatch"):
        R.verify(entry)


def test_truncated_file_is_a_weights_error(tmp_path):
    f = tmp_path / "half.safetensors"
    f.write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00{\"__metad")  # an interrupted copy
    with pytest.raises(W.WeightsError, match="incomplete or damaged"):
        W.read_header(f)
