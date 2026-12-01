"""Takes: previous renders kept, listed, pruned and restored."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
from pathlib import Path

import pytest

from corridorkey import outputs as outputs_mod
from corridorkey.outputs import (
    OWNER_FILE, TAKES_DIR, OutputTransaction, list_takes, read_outputs, restore_take,
)


def render(root, source, tag, *, keep=0, clip="shot", key="alpha", frames=2):
    tx = OutputTransaction(root, source, clip, keep_takes=keep)
    folder = tx.stage / f"{clip}_{key}_exr"
    folder.mkdir()
    for i in range(frames):
        (folder / f"frame_{i:06d}.exr").write_bytes(tag.encode() * (i + 1))
    return tx.commit({"native_fps": 24.0, "outputs": {
        key: {"path": folder.name, "profile": "linear_rec709"}}}, frames)


def content(root, clip="shot", key="alpha"):
    return (root / f"{clip}_{key}_exr" / "frame_000000.exr").read_bytes()


@pytest.fixture
def env(tmp_path):
    source = tmp_path / "shot.mov"
    source.write_bytes(b"x")
    return source, tmp_path / "out"


def test_keep_zero_has_no_takes_dir(env):
    source, root = env
    render(root, source, "a")
    render(root, source, "b")
    assert not (root / TAKES_DIR).exists()
    assert not (root / ".staging").exists()
    assert list_takes(root, source, "shot") == []


def test_recommit_archives_previous_render(env):
    source, root = env
    first = render(root, source, "a", keep=2)
    assert list_takes(root, source, "shot") == []
    render(root, source, "b", keep=2)
    takes = list_takes(root, source, "shot")
    assert len(takes) == 1
    take = takes[0]
    assert take["id"] == first["transaction"]
    assert content(root) == b"b"
    path = take["outputs"]["alpha"]
    assert path.is_absolute() and path.parent == root / TAKES_DIR / take["id"]
    assert (path / "frame_000000.exr").read_bytes() == b"a"
    assert take["created"] > 0
    assert take["metadata"]["native_fps"] == 24.0
    info = json.loads((root / TAKES_DIR / take["id"] / "take.json").read_text())
    assert info["clip"] == "shot" and info["outputs"]["alpha"]["revision"] == first["transaction"]
    assert not (root / ".staging").exists()


def test_prune_and_order_newest_first(env):
    source, root = env
    ids = [render(root, source, t, keep=2)["transaction"] for t in "abcd"]
    takes = list_takes(root, source, "shot")
    assert [t["id"] for t in takes] == [ids[2], ids[1]]  # a pruned, newest first
    assert content(root) == b"d"
    assert not (root / TAKES_DIR / ids[0]).exists()


def test_takes_are_per_clip(env):
    source, root = env
    render(root, source, "a", keep=1)
    render(root, source, "b", keep=1)
    assert len(list_takes(root, source, "shot")) == 1
    assert list_takes(root, source, "other") == []
    # Another source never sees them.
    other = root.parent / "other.mov"
    other.write_bytes(b"y")
    assert list_takes(root, other, "shot") == []


def test_read_outputs_ignores_takes(env):
    source, root = env
    render(root, source, "a", keep=3)
    render(root, source, "b", keep=3)
    found = read_outputs(root, source, "shot")
    assert list(found) == ["alpha"]
    assert found["alpha"] == root / "shot_alpha_exr"
    # A takes directory is not a conflicting user file for a new render.
    render(root, source, "c", keep=3)
    assert len(list_takes(root, source, "shot")) == 2


def test_restore_take_swaps_current_and_take(env):
    source, root = env
    render(root, source, "a", keep=3)
    render(root, source, "b", keep=3)
    take = list_takes(root, source, "shot")[0]
    published = restore_take(root, source, "shot", take["id"], keep_takes=3)
    assert content(root) == b"a"
    snapshot = read_outputs(root, source, "shot")
    assert snapshot.entries["alpha"]["revision"] == published["transaction"]
    assert snapshot.entries["alpha"]["frame_count"] == 2
    after = list_takes(root, source, "shot")
    assert len(after) == 1 and take["id"] not in [t["id"] for t in after]
    assert (after[0]["outputs"]["alpha"] / "frame_000000.exr").read_bytes() == b"b"
    assert not (root / ".staging").exists()


def test_restore_take_without_keeping_drops_current(env):
    source, root = env
    render(root, source, "a", keep=3)
    render(root, source, "b", keep=3)
    take = list_takes(root, source, "shot")[0]
    restore_take(root, source, "shot", take["id"], keep_takes=0)
    assert content(root) == b"a"
    assert list_takes(root, source, "shot") == []


def test_restore_checks_ownership_and_id(env, tmp_path):
    source, root = env
    render(root, source, "a", keep=3)
    render(root, source, "b", keep=3)
    take = list_takes(root, source, "shot")[0]
    other = tmp_path / "other.mov"
    other.write_bytes(b"y")
    with pytest.raises(ValueError):
        restore_take(root, other, "shot", take["id"], 1)
    with pytest.raises(ValueError):
        restore_take(root, source, "shot", "../x", 1)
    with pytest.raises(ValueError):
        restore_take(root, source, "shot", "missing", 1)
    assert content(root) == b"b"


def test_archive_failure_falls_back_to_deleting_backup(env, monkeypatch, capsys):
    source, root = env
    render(root, source, "a", keep=3)
    real = outputs_mod.atomic_json

    def failing(path, value):
        if path.name == "take.json":
            raise OSError("disk full")
        return real(path, value)

    monkeypatch.setattr(outputs_mod, "atomic_json", failing)
    render(root, source, "b", keep=3)
    assert content(root) == b"b"
    assert list_takes(root, source, "shot") == []
    assert "Could not keep previous take" in capsys.readouterr().err
    assert not (root / ".staging").exists()
    assert not list((root / TAKES_DIR).glob("*/shot_alpha_exr"))
    assert read_outputs(root, source, "shot").entries["alpha"]["frame_count"] == 2


def test_partial_take_without_manifest_is_ignored(env):
    source, root = env
    render(root, source, "a", keep=3)
    render(root, source, "b", keep=3)
    take = list_takes(root, source, "shot")[0]
    (root / TAKES_DIR / take["id"] / "take.json").unlink()
    assert list_takes(root, source, "shot") == []
    assert (root / OWNER_FILE).exists()


# --- GUI ---------------------------------------------------------------------

def test_infer_args_keep_takes():
    from gui.clips import Clip
    from gui.command import JobSettings, infer_args
    clip = Clip(Path("/tmp/a.mov"), Path("/tmp/a.mov"), False)
    on = infer_args(clip, JobSettings(keep_takes=4), Path("/tmp/out"))
    assert on[on.index("--keep_takes") + 1] == "4"
    assert "--keep_takes" not in infer_args(clip, JobSettings(keep_takes=0), Path("/tmp/out"))


def test_keep_takes_is_global_field():
    from gui.command import GLOBAL_FIELDS, JobSettings, resolve_settings
    assert "keep_takes" in GLOBAL_FIELDS
    own = JobSettings(keep_takes=1)
    assert resolve_settings(own, JobSettings(keep_takes=5)).keep_takes == 5


def test_estimate_summary_mentions_takes():
    from gui.estimate import summary_text
    est = {"vram_gb": 1.0, "disk_bytes": 10, "frames": 3, "window": 8}
    assert "previous takes kept: 3" in summary_text(est, None, True, 3)
    assert "previous takes" not in summary_text(est, None, True, 0)


def test_viewer_lists_takes_and_requests_restore(env):
    from PySide6.QtCore import QObject, QSettings, Signal
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication
    from gui.clips import Clip
    from gui.viewer import ViewerPanel

    class Loader(QObject):
        loaded = Signal(str, int, int, float, QImage)
        failed = Signal(str, str)
        count_corrected = Signal(str, int)

        def __init__(self):
            super().__init__()
            self.requests = []

        def request(self, path, index, **kwargs):
            self.requests.append((str(path), kwargs))

        def shutdown(self):
            pass

    QApplication.instance() or QApplication([])
    source, root = env
    render(root, source, "a", keep=3)
    render(root, source, "b", keep=3)
    clip = Clip(source, source, False)
    loader = Loader()
    viewer = ViewerPanel(loader)
    viewer.set_clip(clip, read_outputs(root, source, "shot"), root)
    assert viewer.take_combo.count() == 2
    assert viewer.take_combo.itemText(0) == "Current"
    assert viewer.take_combo.itemText(1).startswith("Take · ")
    assert not viewer.take_button.isEnabled()
    # Selecting a take shows its files, without a revision guard.
    viewer.take_combo.setCurrentIndex(1)
    viewer._on_take_activated(1)
    take = list_takes(root, source, "shot")[0]
    assert viewer._paths["alpha"] == take["outputs"]["alpha"]
    assert "alpha" not in viewer._output_revisions
    assert viewer.take_button.isEnabled()
    got = []
    viewer.restore_take_requested.connect(lambda *a: got.append(a))
    viewer.take_button.click()
    assert got == [(clip, root, take["id"])]
    viewer.show_current_take()
    viewer.set_clip(clip, read_outputs(root, source, "shot"), root)
    assert viewer._paths["alpha"] == root / "shot_alpha_exr"
    assert "alpha" in viewer._output_revisions
    viewer.shutdown()
