"""Settings stay editable while the queue renders; only the running clip is locked."""
from PySide6.QtWidgets import QApplication

from gui.clips import Clip, QUEUED, RUNNING
from gui.command import JobSettings
from gui import runner as runner_module

# Reuse the isolated-window fixture and helpers of the per-clip settings tests.
from test_gui_clip_settings import add_clips, pick, window  # noqa: F401


def _fake_infer(monkeypatch, seen, on_call=None):
    def fake(clip, settings, output_dir):
        seen.append((clip.name, settings))
        if on_call:
            on_call(clip)
        raise ValueError("stop before spawning a process")
    monkeypatch.setattr(runner_module, "infer_args", fake)


def test_runner_reads_current_defaults_for_each_clip(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    current = {"settings": JobSettings(despill_method="min", temp_dir=str(tmp_path / "t1"))}
    clips = [Clip(tmp_path / f"{n}.mov", tmp_path / f"{n}.mov", False) for n in ("a", "b")]
    pending = iter(clips)
    seen = []

    def after_first(clip):
        if clip is clips[0]:  # the user edits defaults while the first clip renders
            current["settings"] = JobSettings(despill_method="max", temp_dir=str(tmp_path / "t2"))

    _fake_infer(monkeypatch, seen, after_first)
    runner = runner_module.QueueRunner()
    runner.start(lambda: next(pending, None), lambda: current["settings"])
    assert [n for n, _ in seen] == ["a", "b"]
    assert seen[0][1].despill_method == "min" and seen[1][1].despill_method == "max"
    assert (tmp_path / "t2").is_dir()  # global fields follow the current defaults too


def test_runner_still_accepts_plain_settings(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    clip = Clip(tmp_path / "a.mov", tmp_path / "a.mov", False)
    pending = iter([clip])
    seen = []
    _fake_infer(monkeypatch, seen)
    runner = runner_module.QueueRunner()
    runner.start(lambda: next(pending, None), JobSettings(despill_method="max", temp_dir=str(tmp_path / "t")))
    assert seen[0][1].despill_method == "max"


def test_run_queue_passes_live_defaults_and_keeps_panel_enabled(window, tmp_path, monkeypatch):  # noqa: F811
    add_clips(window, tmp_path, "a.mov")
    (tmp_path / "a.mov").write_bytes(b"x")
    captured = {}
    monkeypatch.setattr(window.runner, "start", lambda nxt, settings: captured.update(settings=settings))
    monkeypatch.setattr(window, "_check_disk_space", lambda clips: True)
    window.run_queue()
    assert callable(captured["settings"])
    assert window.settings.isEnabled()
    pick(window.settings.despill_method, "max")  # no selection: edits the defaults
    assert captured["settings"]().despill_method == "max"


def test_running_clip_locked_but_panel_enabled(window, tmp_path):  # noqa: F811
    a, b = add_clips(window, tmp_path, "a.mov", "b.mov")
    a.status = RUNNING
    window.queue.select(a)
    window._show_selection()
    assert window.settings.isEnabled()
    assert not window.settings._sections.isEnabled()
    assert "locked" in window.settings.target_label.text()
    pick(window.settings.despill_color, "green")
    assert a.settings.despill_color == "auto"
    assert window.settings.copy_all_button.isEnabled() and window.settings.make_default_button.isEnabled()
    assert not window.settings.reset_button.isEnabled()
    # A queued clip is editable at the same time.
    window.queue.select(b)
    window._show_selection()
    assert window.settings._sections.isEnabled()
    pick(window.settings.despill_color, "blue")
    assert b.settings.despill_color == "blue" and a.settings.despill_color == "auto"


def test_mixed_selection_edits_only_non_running_and_undo_spares_running(window, tmp_path):  # noqa: F811
    a, b = add_clips(window, tmp_path, "a.mov", "b.mov")
    a.status = RUNNING
    window.queue.select(a)
    window.queue._items[b].setSelected(True)
    window._show_selection()
    assert {c.name for c in window.settings.targets()} == {"a", "b"}
    assert window.settings._sections.isEnabled()
    pick(window.settings.despill_color, "blue")
    assert b.settings.despill_color == "blue" and a.settings.despill_color == "auto"
    window.undo_stack.undo()
    assert b.settings.despill_color == "auto" and a.settings.despill_color == "auto"
    window.undo_stack.redo()
    assert b.settings.despill_color == "blue" and a.settings.despill_color == "auto"
    assert a.status == RUNNING and b.status == QUEUED
