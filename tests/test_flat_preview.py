from __future__ import annotations

import os
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from corridorkey.outputs import OutputTransaction, read_outputs
from gui import frames
from gui.clips import Clip
from gui.frames import FrameLoader
from gui.viewer import ViewerPanel


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def publish(root: Path, source: Path, *, keys=("fg",), value=0.2, count=1):
    tx = OutputTransaction(root, source, "shot")
    outputs = {}
    for key in keys:
        folder = tx.stage / f"shot_{key}_exr"
        folder.mkdir()
        for index in range(count):
            (folder / f"frame_{index:06d}.exr").write_bytes(bytes([int(value * 255)]) * 16)
        outputs[key] = {"path": folder.name, "profile": "linear_rec709"}
    tx.commit({"outputs": outputs}, count)
    return read_outputs(root, source, "shot")


def pump_until(app, predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    app.processEvents()
    return bool(predicate())


def install_fake_source(monkeypatch, *, read_entered=None, allow_read=None):
    created = []

    class FakeFrameSource:
        def __init__(self, path, linear_float=True, cutout=False, sequence_fps=24.0,
                     cutout_linear=False, profile_id="legacy", display_transform=True,
                     input_range="auto", *, manifest_entry=None):
            self.path = Path(path)
            self.linear_float = linear_float
            self.cutout = cutout
            self.cutout_linear = cutout_linear
            self.profile_id = profile_id
            self.display_transform = display_transform
            self.input_range = input_range
            self._identity = None
            self.files = [self.path]
            self._interrupted = threading.Event()
            self.count = ((manifest_entry or {}).get("frame_count") or (3 if not created else 1))
            self.fps = sequence_fps
            self.color = (32, 64, 96) if not created else (192, 160, 128)
            created.append(self)

        def read(self, index):
            if read_entered is not None:
                read_entered.set()
            if allow_read is not None:
                assert allow_read.wait(2.0)
            arr = np.empty((2, 2, 3), dtype=np.uint8)
            arr[:] = self.color
            return arr

        def interrupt(self):
            self._interrupted.set()

        def close(self):
            pass

    monkeypatch.setattr(frames, "FrameSource", FakeFrameSource)
    return created


def request_revision(loader, outputs, root, key="fg", index=0):
    entry = outputs.entries[key]
    loader.request(outputs[key], index, output_revision=(str(root), "shot", key, entry["revision"]))


def test_same_flat_path_rerender_invalidates_cached_source(app, monkeypatch, tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    source.touch()
    first = publish(root, source, count=3)
    created = install_fake_source(monkeypatch)
    loader = FrameLoader()
    loaded = []
    loader.loaded.connect(lambda path, index, count, fps, image: loaded.append((count, image.pixelColor(0, 0).red())))
    path_before = first["fg"]
    try:
        request_revision(loader, first, root)
        assert pump_until(app, lambda: len(loaded) == 1)
        assert loaded[0][0] == 3

        second = publish(root, source, count=1, value=0.9)
        assert second["fg"] == path_before  # the public flat directory name is reused
        assert first.entries["fg"]["revision"] != second.entries["fg"]["revision"]
        request_revision(loader, second, root)
        assert pump_until(app, lambda: len(loaded) == 2)
        assert loaded[1][0] == 1
        assert loaded[1][1] == 192
        assert len(created) == 2
    finally:
        loader.shutdown()
        app.processEvents()


def test_replacement_while_decode_is_in_flight_rejects_frame(app, monkeypatch, tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    source.touch()
    first = publish(root, source)
    entered, allow = threading.Event(), threading.Event()
    install_fake_source(monkeypatch, read_entered=entered, allow_read=allow)
    loader = FrameLoader()
    loaded, failed = [], []
    loader.loaded.connect(lambda *args: loaded.append(args))
    loader.failed.connect(lambda path, message: failed.append((path, message)))
    publication = []
    try:
        request_revision(loader, first, root)
        assert entered.wait(2.0)
        publishing = threading.Thread(
            target=lambda: publication.append(publish(root, source, value=0.8)), daemon=True)
        publishing.start()
        time.sleep(0.05)
        assert publishing.is_alive()  # publication waits for the guarded decoder read
        allow.set()
        publishing.join(timeout=2.0)
        assert not publishing.is_alive()
        assert publication
        assert pump_until(app, lambda: bool(failed))
        assert loaded == []
        assert "reselect" in failed[0][1].lower()
    finally:
        allow.set()
        loader.shutdown()
        app.processEvents()


def test_failed_publication_rollback_cannot_expose_temporary_pixels(
        app, monkeypatch, tmp_path):
    import corridorkey.outputs as outputs_module

    source, root = tmp_path / "shot.mov", tmp_path / "out"
    source.touch()
    first = publish(root, source, value=0.2)
    entered_replace, allow_failure = threading.Event(), threading.Event()
    original_atomic_json = outputs_module.atomic_json

    def fail_manifest_after_files_installed(path, value):
        if path.name == "shot_color.json":
            entered_replace.set()
            assert allow_failure.wait(2.0)
            raise OSError("simulated manifest publication failure")
        return original_atomic_json(path, value)

    monkeypatch.setattr(outputs_module, "atomic_json", fail_manifest_after_files_installed)
    decode_started = threading.Event()

    class MarkerSource:
        def __init__(self, path, linear_float=True, cutout=False, sequence_fps=24.0,
                     cutout_linear=False, profile_id="legacy", display_transform=True,
                     input_range="auto", *, manifest_entry=None):
            self.path = Path(path)
            self.linear_float, self.cutout = linear_float, cutout
            self.cutout_linear, self.profile_id = cutout_linear, profile_id
            self.display_transform, self.input_range = display_transform, input_range
            self._identity = None
            self._interrupted = threading.Event()
            self.files = [self.path / "frame_000000.exr"]
            self.count = (manifest_entry or {}).get("frame_count", 1)
            self.fps = sequence_fps

        def read(self, index):
            decode_started.set()
            value = self.files[index].read_bytes()[0]
            return np.full((2, 2, 3), value, dtype=np.uint8)

        def interrupt(self):
            self._interrupted.set()

        def close(self):
            pass

    monkeypatch.setattr(frames, "FrameSource", MarkerSource)
    loader = FrameLoader()
    loaded, failed, render_errors = [], [], []
    loader.loaded.connect(lambda path, index, count, fps, image:
                          loaded.append(image.pixelColor(0, 0).red()))
    loader.failed.connect(lambda path, message: failed.append(message))

    def failed_render():
        try:
            publish(root, source, value=0.9)
        except Exception as exc:
            render_errors.append(exc)

    try:
        rendering = threading.Thread(target=failed_render, daemon=True)
        rendering.start()
        assert entered_replace.wait(2.0)
        request_revision(loader, first, root)
        # The reader must wait until rollback has restored the old directory.
        time.sleep(0.05)
        assert not decode_started.is_set()
        allow_failure.set()
        rendering.join(timeout=2.0)
        assert not rendering.is_alive()
        assert len(render_errors) == 1
        assert isinstance(render_errors[0], OSError)
        assert pump_until(app, lambda: bool(loaded) or bool(failed))
        assert loaded == [int(0.2 * 255)]
        assert failed == []
    finally:
        allow_failure.set()
        loader.shutdown()
        app.processEvents()


def test_queued_loaded_frame_revalidates_at_ui_delivery(app, tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    source.touch()
    first = publish(root, source)
    loader = FrameLoader()
    loaded, failed = [], []
    loader.loaded.connect(lambda *args: loaded.append(args))
    loader.failed.connect(lambda path, message: failed.append((path, message)))
    try:
        path = first["fg"]
        revision = (str(root), "shot", "fg", first.entries["fg"]["revision"])
        with loader._cond:
            loader._generation = 1
            loader._latest_request = (str(path), 0, True, False, 24.0, False,
                                     "legacy", True, "auto", revision, 1)
        image = QImage(2, 2, QImage.Format.Format_RGB888)
        loader._loaded_for_generation.emit(1, str(path), 0, 1, 24.0, image)
        publish(root, source, value=0.8)
        app.processEvents()
        assert loaded == []
        assert failed and "reselect" in failed[0][1].lower()
    finally:
        loader.shutdown()
        app.processEvents()


def test_subset_publication_keeps_untouched_output_revision_valid(app, monkeypatch, tmp_path):
    source, root = tmp_path / "shot.mov", tmp_path / "out"
    source.touch()
    first = publish(root, source, keys=("fg", "checker"))
    unchanged_revision = first.entries["fg"]["revision"]
    second = publish(root, source, keys=("checker",), value=0.7)
    assert second.entries["fg"]["revision"] == unchanged_revision

    created = install_fake_source(monkeypatch)
    loader = FrameLoader()
    loaded, failed = [], []
    loader.loaded.connect(lambda *args: loaded.append(args))
    loader.failed.connect(lambda path, message: failed.append((path, message)))
    try:
        request_revision(loader, first, root, key="fg")
        assert pump_until(app, lambda: bool(loaded) or bool(failed))
        assert len(loaded) == 1
        assert failed == []
        assert len(created) == 1
    finally:
        loader.shutdown()
        app.processEvents()


def test_viewer_passes_manifest_revision_only_for_output_preview(app, tmp_path):
    class Loader(QObject):
        loaded = Signal(str, int, int, float, object)
        failed = Signal(str, str)

        def __init__(self):
            super().__init__()
            self.requests = []

        def request(self, path, index, **kwargs):
            self.requests.append((path, kwargs))

    source, root = tmp_path / "shot.mov", tmp_path / "out"
    source.touch()
    outputs = publish(root, source)
    loader = Loader()
    viewer = ViewerPanel(loader)
    try:
        viewer.set_clip(Clip(source, source, False), outputs, root)
        assert loader.requests[-1][1]["output_revision"] is None
        viewer.show_view("fg")
        assert loader.requests[-1][1]["output_revision"] == (
            str(root), "shot", "fg", outputs.entries["fg"]["revision"])
    finally:
        viewer.close()
