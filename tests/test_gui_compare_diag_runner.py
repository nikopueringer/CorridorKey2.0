from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QObject, QProcess, Signal
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from gui import diagnostics
from gui.clips import FAILED, Clip
from gui.runner import QueueRunner
from gui.viewer import (
    ViewerPanel, clamp_fraction, near_wipe_line, normalize_mode, pick_compare_view,
    wipe_fraction, wipe_x,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FakeLoader(QObject):
    loaded = Signal(str, int, int, float, QImage)
    failed = Signal(str, str)
    count_corrected = Signal(str, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.requests = []

    def request(self, path, index, **kwargs):
        self.requests.append((str(path), index, kwargs))

    def shutdown(self):
        pass


def test_wipe_math():
    assert wipe_x(200, 0.25) == 50
    assert wipe_fraction(200, 50) == 0.25
    assert wipe_fraction(200, -30) == 0.0 and wipe_fraction(200, 999) == 1.0
    assert wipe_fraction(0, 5) == 0.5
    assert clamp_fraction(2) == 1.0
    assert near_wipe_line(200, 0.5, 105) and not near_wipe_line(200, 0.5, 130)
    assert normalize_mode("bogus") == "single" and normalize_mode("wipe") == "wipe"
    assert pick_compare_view("alpha", "fg", ["input", "alpha"]) == "input"
    assert pick_compare_view("alpha", "fg", ["input", "fg"]) == "fg"


def test_compare_mode_requests_both_views_for_same_frame(app, tmp_path):
    loader = FakeLoader()
    viewer = ViewerPanel(loader)
    clip = Clip(tmp_path / "a.mov", tmp_path / "a.mov", False)
    outputs = {"alpha": tmp_path / "alpha.mov", "fg": tmp_path / "fg.mov"}
    viewer.set_clip(clip, outputs)
    viewer.show_view("alpha")
    assert viewer.mode() == "single" and viewer._compare_loader is None
    viewer.set_mode("wipe")
    assert viewer.compare_view() == "input"
    assert viewer.image.mode == "wipe"
    assert viewer._compare_loader is not None
    (path, index, _), = viewer._compare_loader.requests[-1:]
    assert path == str(clip.source) and index == viewer._index
    assert loader.requests[-1][0] == str(outputs["alpha"])  # main loader untouched
    # Compare results do not touch the main frame state.
    image = QImage(4, 4, QImage.Format.Format_RGB32)
    image.fill(QColor("red"))
    viewer._compare_loader.loaded.emit(str(clip.source), 0, 5, 24.0, image)
    assert viewer.image.has_compare() and not viewer.image.has_image()
    # A late result for a different view is dropped.
    viewer._compare_loader.loaded.emit(str(outputs["fg"]), 0, 5, 24.0, QImage())
    assert viewer.image.has_compare()
    viewer.set_compare_view("fg")
    assert not viewer.image.has_compare()
    viewer.set_mode("side")
    assert viewer.image.mode == "side"
    viewer.set_mode("single")
    assert viewer.mode() == "single" and not viewer.image.has_compare()


def test_trimmed_output_compares_matching_source_frames(app, tmp_path):
    from corridorkey.outputs import OutputSnapshot
    from gui.main_window import MainWindow
    from types import SimpleNamespace

    loader = FakeLoader()
    viewer = ViewerPanel(loader)
    clip = Clip(tmp_path / "a.mov", tmp_path / "a.mov", False)
    outputs = OutputSnapshot({"alpha": tmp_path / "alpha.mov"}, {}, {
        "alpha": {"start_frame": 100, "frame_count": 5}})
    viewer.set_clip(clip, outputs)
    viewer.show_view("alpha")
    viewer._on_loaded(str(outputs["alpha"]), 0, 5, 24.0, QImage(4, 4, QImage.Format.Format_RGB32))
    viewer.set_mode("wipe")
    assert viewer._compare_loader.requests[-1][1] == 100
    assert MainWindow._viewer_frame(SimpleNamespace(viewer=viewer)) == 100
    viewer.show_view("input")
    assert loader.requests[-1][1] == 100
    viewer.set_compare_view("alpha")
    assert viewer._compare_loader.requests[-1][1] == 0
    before = len(viewer._compare_loader.requests)
    viewer._seek(99)  # No corresponding rendered frame: do not show clamped frame 0.
    assert len(viewer._compare_loader.requests) == before
    assert not viewer.image.has_compare()
    viewer.shutdown()


def test_compare_ignores_late_frame_for_same_path(app, tmp_path):
    viewer = ViewerPanel(FakeLoader())
    clip = Clip(tmp_path / "a.mov", tmp_path / "a.mov", False)
    viewer.set_clip(clip, {"alpha": tmp_path / "alpha.mov"})
    viewer.show_view("alpha")
    viewer.set_mode("wipe")
    viewer._seek(2)
    image = QImage(4, 4, QImage.Format.Format_RGB32)
    viewer._on_compare_loaded(str(clip.source), 0, 5, 24.0, image)
    assert not viewer.image.has_compare()
    viewer._on_compare_loaded(str(clip.source), 2, 5, 24.0, image)
    assert viewer.image.has_compare()
    viewer.shutdown()


def test_runner_failed_to_start_stops_run(app, tmp_path):
    runner = QueueRunner()
    clips = [Clip(tmp_path / n, tmp_path / n, False) for n in ("a.mov", "b.mov")]
    pending = list(clips)
    runner._next_clip = lambda: pending.pop(0) if pending else None
    runner._clip = clips[0]
    runner._proc = QProcess()
    done, logs = [], []
    runner.finished.connect(lambda: done.append(True))
    runner.log.connect(logs.append)
    runner._on_error(QProcess.ProcessError.FailedToStart)
    assert clips[0].status == FAILED
    assert done == [True]
    assert len(pending) == 2  # no further clip was requested
    assert runner._proc is None
    assert any("could not be started" in line for line in logs)


class FakeEngine:
    def __init__(self, running):
        self.proc = object() if running else None
        self.calls = []

    def start(self):
        self.calls.append("start")
        self.proc = object()

    def stop(self):
        self.calls.append("stop")
        self.proc = None


def _window_stub(running):
    from gui import main_window
    from PySide6.QtWidgets import QLabel, QPlainTextEdit, QPushButton

    class Stub:
        pass

    w = Stub()
    w.engine = FakeEngine(running)
    w.log = QPlainTextEdit()
    w.engine_status = QLabel()
    for name in ("engine_button", "settings", "run_button", "import_queue_button", "stop_button"):
        setattr(w, name, QPushButton())
    from PySide6.QtWidgets import QProgressBar
    w.progress = QProgressBar()
    w.status = QLabel()
    w._counts = {}
    w.runner = Stub()
    w.clip_box = Stub()
    w.clip_box.refresh = lambda: None
    from collections import Counter
    w._counts = Counter()
    return main_window, w


@pytest.mark.parametrize("running", [True, False])
def test_engine_restarts_after_run_only_if_it_was_running(app, running):
    main_window, w = _window_stub(running)
    w._engine_paused = running
    w.engine.proc = None  # stopped when the run began
    main_window.MainWindow._on_run_finished(w)
    assert w.engine.calls == (["start"] if running else [])
    assert w._engine_paused is False


def test_parse_report_and_zip(app, tmp_path):
    out = ("noise\nCK_CHECK_JSON " + json.dumps([
        {"key": "os", "status": "ok", "text": "Darwin"},
        {"key": "weights", "status": "error", "text": "missing runtime asset(s)"},
        {"key": "x", "status": "weird", "text": "?"}]))
    items = diagnostics.parse_check_output(out)
    assert [i.status for i in items] == ["ok", "error", "warning"]
    text = diagnostics.report_text(items)
    assert "[OK]" in text and "[FAIL] missing" in text
    broken = diagnostics.parse_check_output("Traceback\nboom")
    assert broken[0].status == "error" and "boom" in broken[0].text

    data = tmp_path / "data"
    data.mkdir()
    (data / "queue.json").write_text("{}")
    (data / "queue.render.log").write_text("log")
    (data / "movie.mov").write_bytes(b"x")
    target = tmp_path / "support.zip"
    names = diagnostics.write_support_zip(target, items, data, "gui log text")
    with zipfile.ZipFile(target) as z:
        assert sorted(z.namelist()) == sorted(names)
        assert {"system_check.txt", "system_check.json", "gui_log.txt",
                "app_data/queue.json", "app_data/queue.render.log"} <= set(names)
        assert not any(n.endswith(".mov") for n in names)
        assert z.read("gui_log.txt") == b"gui log text"
        assert json.loads(z.read("system_check.json"))[1]["key"] == "weights"


def test_system_check_script_runs_without_gui_imports(app, tmp_path):
    import subprocess
    import sys
    root = Path(diagnostics.ROOT)
    done = subprocess.run([sys.executable, "-c", diagnostics.CHECK_SCRIPT, str(root),
                           str(tmp_path / "scratch"), str(tmp_path)],
                          capture_output=True, text=True, timeout=180)
    items = diagnostics.parse_check_output(done.stdout)
    assert {"os", "python", "torch", "ffmpeg", "weights", "disk_scratch"} <= {i.key for i in items}
