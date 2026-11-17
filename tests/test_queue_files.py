"""User queue files round-trip independently of live render ownership."""
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from gui.clips import Clip, DONE, FAILED, HINT_VIDEO, QUEUED, RUNNING
from gui.command import JobSettings
from gui.session import (
    SessionLoadError, SessionSaveError, SessionState, export_queue_file, load_queue_file,
)


def sample(root):
    clips = [Clip(root / name, root / name, False, HINT_VIDEO,
                  root / "маска.mov", "blackmagic_film_gen5_bmdwidegamut", status,
                  0.5 if status != DONE else 1.0, "detail", "timing", root / f"out_{name}")
             for name, status in (("первый.mov", DONE), ("второй.mov", RUNNING), ("третий.mov", FAILED))]
    return SessionState(clips, JobSettings(
        outputs=["alpha", "cutout"], output_format="prores", input_range="legal",
        display_mapping="opendrt_sylvan", despill_strength=0.25,
        output_parent=str(root / "renders"), temp_dir=str(root / "scratch")),
        [str(clips[1].source)],
        dict(token="live-token", source=str(clips[1].source), output_dir=str(clips[1].output_dir)))


def test_readable_queue_round_trip_without_live_job_or_mutating_original(tmp_path):
    original = sample(tmp_path)
    path = tmp_path / "очередь.txt"
    export_queue_file(path, original)
    text = path.read_text(encoding="utf-8")
    assert "первый.mov" in text and "\n  " in text
    assert "live-token" not in text
    restored = load_queue_file(path)
    assert [c.source for c in restored.clips] == [c.source for c in original.clips]
    assert [c.status for c in restored.clips] == [DONE, QUEUED, FAILED]
    assert restored.clips[1].progress == 0
    assert restored.clips[1].hint_path == original.clips[1].hint_path
    assert restored.clips[1].input_color_space == original.clips[1].input_color_space
    assert restored.clips[0].output_dir == original.clips[0].output_dir
    assert restored.settings == original.settings
    assert restored.selected_sources == original.selected_sources
    assert restored.active_job is None
    assert original.active_job["token"] == "live-token"
    assert original.clips[1].status == RUNNING
    assert not restored.clips[0].source.exists()  # disconnected media is retained


def test_relative_paths_resolve_beside_queue_and_import_discards_job_token(tmp_path):
    path = tmp_path / "nested" / "queue.json"
    export_queue_file(path, sample(tmp_path))
    payload = json.loads(path.read_text())
    payload["clips"] = [payload["clips"][1]]
    payload["clips"][0].update(path="media/a.mov", source="media/a.mov",
                               hint_path="media/hint.exr", output_dir="renders/a")
    payload["selected_sources"] = ["media/a.mov"]
    payload["settings"].update(output_parent="renders", temp_dir="scratch")
    payload["active_job"] = {"token": "foreign-job"}
    path.write_text(json.dumps(payload), encoding="utf-8-sig")
    state = load_queue_file(path)
    assert state.clips[0].source == path.parent / "media/a.mov"
    assert state.clips[0].hint_path == path.parent / "media/hint.exr"
    assert state.clips[0].output_dir == path.parent / "renders/a"
    assert state.settings.output_parent == str(path.parent / "renders")
    assert state.settings.temp_dir == str(path.parent / "scratch")
    assert state.selected_sources == [str(state.clips[0].source)]
    assert state.active_job is None


@pytest.mark.parametrize("corruption", ["json", "version", "format", "duplicate", "profile", "setting"])
def test_reject_invalid_queue_without_changing_file(tmp_path, corruption):
    path = tmp_path / "queue.json"
    export_queue_file(path, sample(tmp_path))
    payload = json.loads(path.read_text())
    if corruption == "json":
        path.write_text('{"partial":')
    else:
        if corruption == "version": payload["version"] = 999
        if corruption == "format": payload["format"] = "unrelated"
        if corruption == "duplicate": payload["clips"].append(payload["clips"][0])
        if corruption == "profile": payload["clips"][0]["input_color_space"] = "unknown-camera"
        if corruption == "setting": payload["settings"]["display_mapping"] = "unknown-preset"
        path.write_text(json.dumps(payload))
    before = path.read_bytes()
    with pytest.raises(SessionLoadError):
        load_queue_file(path)
    assert path.read_bytes() == before


@pytest.fixture
def window(tmp_path, monkeypatch):
    from gui.gpu import GpuMonitor
    from gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    previous = (app.organizationName(), app.applicationName())
    app.setOrganizationName("CorridorKey-QueueFile-Tests")
    app.setApplicationName(tmp_path.name)
    QSettings().clear()
    monkeypatch.setattr(GpuMonitor, "_poll", lambda self: None)
    w = MainWindow(session_path=tmp_path / "app-data/queue.json")
    old = Clip(tmp_path / "old.mov", tmp_path / "old.mov", False)
    w.queue.add([old])
    w.queue.select(old)
    try:
        yield w
    finally:
        w.close()
        app.processEvents()
        QSettings().clear()
        app.setOrganizationName(previous[0])
        app.setApplicationName(previous[1])


def choose_file(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)


def test_gui_import_replaces_and_persists_settings_without_starting_render(window, tmp_path, monkeypatch):
    path = tmp_path / "export.json"
    state = sample(tmp_path)
    state.selected_sources = []  # Selecting nothing must not reset shared camera settings.
    export_queue_file(path, state)
    choose_file(monkeypatch, path)
    monkeypatch.setattr(window.runner, "start", lambda *args: pytest.fail("Import must not render"))
    window.import_queue_button.click()
    assert [c.source for c in window.queue.clips()] == [c.source for c in state.clips]
    assert [c.status for c in window.queue.clips()] == [DONE, QUEUED, FAILED]
    assert window.settings.settings() == state.settings
    assert window.queue.selected_clips() == []
    assert window.session.load().settings == state.settings
    assert len(window.session.load().clips) == 3
    assert window._active_job is None
    assert "unavailable" in window.status.text()
    # Re-export through the button as well, proving the loaded UI is the snapshot source.
    output = tmp_path / "again.txt"
    choose_file(monkeypatch, output)
    window.export_queue_button.click()
    assert load_queue_file(output).settings == state.settings
    assert [c.status for c in load_queue_file(output).clips] == [DONE, QUEUED, FAILED]


@pytest.mark.parametrize("failure", ["cancel", "invalid", "save"])
def test_unsuccessful_import_preserves_current_queue_and_snapshot(window, tmp_path, monkeypatch, failure):
    path = tmp_path / "import.json"
    export_queue_file(path, sample(tmp_path))
    choose_file(monkeypatch, path)
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: messages.append(args[-1]))
    old_clips, old_settings = window.queue.clips(), window.settings.settings()
    previous = window.session.path.read_bytes()
    if failure == "cancel":
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Cancel)
    elif failure == "invalid":
        path.write_text("not JSON")
    else:
        def fail_save(state):
            raise SessionSaveError("disk full")
        monkeypatch.setattr(window.session, "save", fail_save)
    window.import_queue()
    assert window.queue.clips() == old_clips
    assert window.settings.settings() == old_settings
    assert window.session.path.read_bytes() == previous
    assert bool(messages) == (failure != "cancel")


def test_import_blocked_during_render_but_export_does_not_change_live_state(window, tmp_path, monkeypatch):
    current = window.queue.clips()[0]
    current.status = RUNNING
    window._active_job = dict(token="current-token", source=str(current.source), output_dir=str(tmp_path / "out"))
    window._save_session()
    previous = window.session.path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(QFileDialog, "getOpenFileName", lambda *args: pytest.fail("Must refuse before dialog"))
        patch.setattr(window.runner, "is_running", lambda: True)
        window.import_queue()
        assert "Stop the current render" in window.status.text()
    path = tmp_path / "during-render.json"
    choose_file(monkeypatch, path)
    window.export_queue()
    assert load_queue_file(path).clips[0].status == QUEUED
    assert load_queue_file(path).active_job is None
    assert current.status == RUNNING
    assert window.session.path.read_bytes() == previous


def test_export_cannot_overwrite_active_session(window, monkeypatch):
    before = window.session.path.read_bytes()
    choose_file(monkeypatch, window.session.path)
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: messages.append(args[-1]))
    window.export_queue()
    assert messages and "live queue" in messages[0]
    assert window.session.path.read_bytes() == before


def test_import_waits_for_orphan_render_lease_without_replacing_queue(window, tmp_path, monkeypatch):
    from gui.job_process import try_job_lock

    path = tmp_path / "import.json"
    export_queue_file(path, sample(tmp_path))
    choose_file(monkeypatch, path)
    previous = window.session.path.read_bytes()
    clips = window.queue.clips()
    held = try_job_lock(window.session.path)
    assert held is not None
    try:
        window.import_queue()
        assert window._waiting_for_job
        assert not window.import_queue_button.isEnabled()
        assert window.queue.clips() == clips
        assert window.session.path.read_bytes() == previous
    finally:
        held.unlock()
    window._recover_job()
    assert window.import_queue_button.isEnabled()
    assert window.queue.clips() == clips  # waiting never imports or renders automatically
