"""Crash/restart checks for the GUI's durable render boundary."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from gui.clips import Clip, DONE, FAILED, HINT_VIDEO, QUEUED, RUNNING
from gui.command import JobSettings
from gui.job_process import job_paths, try_job_lock
from gui.session import QueueSession, SessionState, atomic_write_json


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def _wait(app, predicate, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    app.processEvents()
    assert predicate(), "Qt operation did not finish before timeout"


def _clip(root: Path, name: str, status=QUEUED, **kwargs) -> Clip:
    source = root / name
    values = dict(
        path=source,
        source=source,
        is_frames=False,
        hint_kind=HINT_VIDEO,
        hint_path=root / f"{name}.hint.mov",
        input_color_space="apple_log2_awg2",
        status=status,
        progress=0.4,
        detail="saved detail",
        timing_summary="Done · total 0:12 · keying 0:08",
        output_dir=root / f"out_{name}",
    )
    values.update(kwargs)
    return Clip(**values)


def _write_initial_session(path: Path, clips, settings=None, selected_sources=(), active_job=None):
    with QueueSession(path) as session:
        session.save(SessionState(
            clips=list(clips),
            settings=settings or JobSettings(),
            selected_sources=list(selected_sources),
            active_job=active_job,
        ))


def _run_wrapper(session: Path, token: str, script: Path, *args, stdout=None):
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-m", "gui.job_process", "--session", str(session),
         "--token", token, "--", str(script), *map(str, args)],
        cwd=root,
        stdout=stdout if stdout is not None else subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=stdout is None,
        timeout=8,
    )


def test_wrapper_refuses_held_lease_and_superseded_attempt(tmp_path):
    session = tmp_path / "queue.json"
    touched = tmp_path / "inference-started"
    script = tmp_path / "stub.py"
    script.write_text(f"from pathlib import Path\nPath({str(touched)!r}).write_text('started')\n")
    _write_initial_session(session, [], active_job={"token": "current", "source": "s.mov", "output_dir": "out"})

    held = try_job_lock(session)
    assert held is not None
    try:
        result = _run_wrapper(session, "current", script)
        assert result.returncode == 75
        assert "still running" in result.stderr
        assert not touched.exists()
    finally:
        held.unlock()

    superseded = _run_wrapper(session, "old-token", script)
    assert superseded.returncode == 75
    assert "superseded" in superseded.stderr
    assert not touched.exists()


def test_wrapper_writes_matched_completion_receipt(tmp_path):
    session = tmp_path / "queue.json"
    token, source = "attempt-22", str(tmp_path / "clip.mov")
    _write_initial_session(session, [], active_job={
        "token": token, "source": source, "output_dir": str(tmp_path / "out")})
    script = tmp_path / "stub.py"
    script.write_text("print('stub inference completed', flush=True)\n")

    result = _run_wrapper(session, token, script)

    assert result.returncode == 0
    _, receipt_path = job_paths(session)
    receipt = json.loads(receipt_path.read_text())
    assert receipt["token"] == token
    assert receipt["source"] == source
    assert receipt["status"] == "done"
    assert receipt["exit_code"] == 0
    log_path = Path(receipt["log"])
    assert "stub inference completed" in log_path.read_text()


def test_wrapper_survives_parent_closing_stdout_pipe(tmp_path):
    session = tmp_path / "queue.json"
    token = "pipe-close"
    _write_initial_session(session, [], active_job={
        "token": token, "source": "clip.mov", "output_dir": "out"})
    marker = tmp_path / "finished"
    script = tmp_path / "writes_late.py"
    script.write_text(textwrap.dedent(f"""
        import pathlib, time
        time.sleep(0.4)
        print('this write happens after the GUI pipe closes', flush=True)
        pathlib.Path({str(marker)!r}).write_text('ok')
    """))
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "gui.job_process", "--session", str(session),
         "--token", token, "--", str(script)],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    time.sleep(0.15)
    proc.stdout.close()
    assert proc.wait(timeout=8) == 0
    assert marker.read_text() == "ok"
    assert json.loads(job_paths(session)[1].read_text())["status"] == "done"


def _isolate_qsettings(app, tmp_path):
    old = (app.organizationName(), app.applicationName(), QSettings.defaultFormat(),
           QSettings().fileName())
    app.setOrganizationName("CorridorKey-Recovery-Tests")
    app.setApplicationName(f"isolated-{tmp_path.name}")
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    QSettings().clear()
    return old


def _restore_qsettings(app, old):
    QSettings().clear()
    app.setOrganizationName(old[0])
    app.setApplicationName(old[1])
    QSettings.setDefaultFormat(old[2])
    if old[2] == QSettings.Format.IniFormat:
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                          str(Path(old[3]).parent))


def test_main_window_restores_queue_settings_and_skips_completed_clips(qt_app, tmp_path):
    from gui.main_window import MainWindow

    old = _isolate_qsettings(qt_app, tmp_path)
    session_path = tmp_path / "queue.json"
    running = _clip(tmp_path, "interrupted.mov", RUNNING)
    done = _clip(tmp_path, "finished.mov", DONE, progress=1.0)
    queued = _clip(tmp_path, "pending.mov", QUEUED)
    settings = JobSettings(
        outputs=["fg", "cutout"], output_format="exr", exr_dtype="float",
        color_output="source_rgb", frame_dir_fps=50.0, auto_vram=False,
        low_vram=True, hann_chunk=32, hann_stride=16,
    )
    _write_initial_session(session_path, [running, done, queued], settings)
    window = None
    try:
        window = MainWindow(session_path=session_path)
        restored = window.queue.clips()
        by_source = {clip.source.name: clip for clip in restored}
        assert by_source["interrupted.mov"].status == QUEUED
        assert "starts from the first frame" in by_source["interrupted.mov"].detail
        assert by_source["finished.mov"].status == DONE
        assert by_source["pending.mov"].status == QUEUED
        assert by_source["pending.mov"].input_color_space == "apple_log2_awg2"
        assert by_source["pending.mov"].hint_path == tmp_path / "pending.mov.hint.mov"
        assert by_source["pending.mov"].output_dir == tmp_path / "out_pending.mov"
        loaded_settings = window.settings.settings()
        assert loaded_settings.outputs == ["fg", "cutout"]
        assert loaded_settings.output_format == "exr"
        assert loaded_settings.color_output == "source_rgb"
        assert loaded_settings.frame_dir_fps == 50.0

        # A separate completed-only session proves Run queue never rerenders DONE.
        window.close()
        window = None
        _write_initial_session(session_path, [_clip(tmp_path, "finished-only.mov", DONE, progress=1.0)], settings)
        window = MainWindow(session_path=session_path)
        window.run_queue()
        assert not window.runner.is_running()
        assert window.queue.clips()[0].status == DONE
        assert "Nothing pending" in window.status.text()
    finally:
        if window is not None:
            window.close()
            qt_app.processEvents()
        _restore_qsettings(qt_app, old)


def test_busy_orphan_disables_resume_then_reconciles_completion_receipt(qt_app, tmp_path):
    from gui.main_window import MainWindow

    old = _isolate_qsettings(qt_app, tmp_path)
    session_path = tmp_path / "queue.json"
    clip = _clip(tmp_path, "orphan.mov", RUNNING)
    token = "previous-attempt"
    active_job = {"token": token, "source": str(clip.source), "output_dir": str(clip.output_dir)}
    _write_initial_session(session_path, [clip], active_job=active_job)
    held = try_job_lock(session_path)
    assert held is not None
    window = None
    try:
        window = MainWindow(session_path=session_path)
        assert window._waiting_for_job
        assert not window.run_button.isEnabled()
        assert window.queue.clips()[0].status == QUEUED

        atomic_write_json(job_paths(session_path)[1], {
            "token": token, "source": str(clip.source), "status": "done", "exit_code": 0,
        })
        held.unlock()
        held = None
        window._recover_job()

        restored = window.queue.clips()[0]
        assert not window._waiting_for_job
        assert window.run_button.isEnabled()
        assert restored.status == DONE
        assert restored.progress == 1.0
        assert restored.detail == "Completed after the previous window closed."
        assert window._active_job is None
    finally:
        if held is not None:
            held.unlock()
        if window is not None:
            window.close()
            qt_app.processEvents()
        _restore_qsettings(qt_app, old)


def test_queue_runner_pauses_remaining_queue_after_oom(qt_app, monkeypatch, tmp_path):
    from gui import runner as runner_module

    session_path = tmp_path / "queue.json"
    script = tmp_path / "oom_stub.py"
    script.write_text("print('torch.OutOfMemoryError: CUDA out of memory', flush=True)\nraise SystemExit(1)\n")
    monkeypatch.setattr(runner_module, "python_exe", lambda: sys.executable)
    monkeypatch.setattr(runner_module, "infer_args", lambda clip, settings, output: [str(script)])
    first, second = _clip(tmp_path, "oom.mov"), _clip(tmp_path, "must-wait.mov")
    pending = iter([first, second])
    runner = runner_module.QueueRunner()
    runner.session_path = session_path

    def save_before_start(active_job):
        atomic_write_json(session_path, {"version": 1, "clips": [], "settings": {},
                                         "selected_sources": [], "active_job": active_job})

    runner.before_start = save_before_start
    ended = []
    logs = []
    runner.finished.connect(lambda: ended.append(True))
    runner.log.connect(logs.append)
    runner.start(lambda: next(pending, None), JobSettings(temp_dir=str(tmp_path / "temp")))
    _wait(qt_app, lambda: bool(ended))

    assert first.status == FAILED
    assert "GPU memory exhausted" in first.detail
    assert second.status == QUEUED
    assert not runner.is_running()
    assert any("Queue paused after GPU out-of-memory" in line for line in logs)


def test_failed_reconciliation_save_keeps_attempt_token_and_blocks_resume(qt_app, monkeypatch, tmp_path):
    from gui.main_window import MainWindow
    from gui.session import SessionSaveError

    old = _isolate_qsettings(qt_app, tmp_path)
    path = tmp_path / "queue.json"
    clip = _clip(tmp_path, "orphan.mov", RUNNING)
    active = dict(token="unfinished", source=str(clip.source), output_dir=str(clip.output_dir))
    _write_initial_session(path, [clip], active_job=active)
    held = try_job_lock(path)
    assert held is not None
    window = None
    try:
        window = MainWindow(session_path=path)
        held.unlock()
        held = None
        original_save = window.session.save

        def fail_save(_state):
            raise SessionSaveError("simulated full disk")

        monkeypatch.setattr(window.session, "save", fail_save)
        window._recover_job()
        assert window._active_job == active
        assert json.loads(path.read_text())["active_job"] == active
        assert window._session_error
        assert not window.run_button.isEnabled()
        assert not window.runner.is_running()

        monkeypatch.setattr(window.session, "save", original_save)
        window._recover_job()
        assert window._active_job is None
        assert not window._session_error
    finally:
        if held is not None:
            held.unlock()
        if window is not None:
            window.close()
            qt_app.processEvents()
        _restore_qsettings(qt_app, old)
