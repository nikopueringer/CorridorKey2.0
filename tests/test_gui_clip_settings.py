"""Per-clip settings, In/Out ranges, new engine flags and undo/redo in the GUI."""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from gui.clips import Clip, DONE, QUEUED, RUNNING
from gui.command import JobSettings, infer_args, resolve_settings
from gui.session import (
    QueueSession, SessionLoadError, SessionState, export_queue_file, load_queue_file,
)


def make_clip(tmp_path, name="a.mov", **kw):
    return Clip(tmp_path / name, tmp_path / name, False, **kw)


def args_for(clip, settings=None, tmp_path=Path("/tmp")):
    return infer_args(clip, settings or JobSettings(), tmp_path / "out")


# --- command line ------------------------------------------------------------

def test_new_flags_only_when_non_default(tmp_path):
    clip = make_clip(tmp_path)
    plain = args_for(clip)
    for flag in ("--model_scale", "--cutout_premultiplied", "--despill_color",
                 "--despill_method", "--start_frame"):
        assert flag not in plain
    args = args_for(clip, JobSettings(model_scale=0.6667, despill_color="blue",
                                      despill_method="max", cutout_premultiplied=True))
    assert args[args.index("--model_scale") + 1] == "0.6667"
    assert args[args.index("--despill_color") + 1] == "blue"
    assert args[args.index("--despill_method") + 1] == "max"
    assert "--cutout_premultiplied" in args


def test_in_out_range_overrides_global_frame_range(tmp_path):
    settings = JobSettings(num_frames=5, start_mode="middle")
    both = args_for(make_clip(tmp_path, in_frame=10, out_frame=19), settings)
    assert both[both.index("--start_frame") + 1] == "10"
    assert both[both.index("--num_frames") + 1] == "10"
    assert "--start_mode" not in both
    only_in = args_for(make_clip(tmp_path, in_frame=4), settings)
    assert only_in[only_in.index("--start_frame") + 1] == "4"
    assert "--num_frames" not in only_in
    only_out = args_for(make_clip(tmp_path, out_frame=9))
    assert only_out[only_out.index("--start_frame") + 1] == "0"
    assert only_out[only_out.index("--num_frames") + 1] == "10"
    legacy = args_for(make_clip(tmp_path), settings)
    assert "--start_frame" not in legacy and legacy[legacy.index("--num_frames") + 1] == "5"


@pytest.mark.parametrize("in_frame,out_frame", [(-1, None), (None, -3), (5, 4)])
def test_invalid_in_out_rejected(tmp_path, in_frame, out_frame):
    with pytest.raises(ValueError):
        args_for(make_clip(tmp_path, in_frame=in_frame, out_frame=out_frame))


# --- session and queue files -------------------------------------------------

def test_session_round_trip_with_per_clip_settings_and_range(tmp_path):
    a = make_clip(tmp_path, "a.mov", settings=JobSettings(model_scale=0.5, despill_color="green"),
                  in_frame=3, out_frame=9)
    b = make_clip(tmp_path, "b.mov", settings=JobSettings(output_format="exr"))
    defaults = JobSettings(despill_method="min", temp_dir=str(tmp_path / "scratch"))
    session = QueueSession(tmp_path / "queue.json")
    with session:
        session.save(SessionState([a, b], defaults, [], None))
        loaded = session.load()
    assert loaded.settings == defaults
    la, lb = loaded.clips
    assert (la.in_frame, la.out_frame) == (3, 9) and (lb.in_frame, lb.out_frame) == (None, None)
    assert la.settings.model_scale == 0.5 and la.settings.despill_color == "green"
    assert lb.settings.output_format == "exr"
    # App-level fields never differ per clip.
    assert la.settings.temp_dir == defaults.temp_dir
    row = json.loads((tmp_path / "queue.json").read_text())["clips"][0]
    assert "temp_dir" not in row["settings"] and "output_parent" not in row["settings"]


def test_old_session_without_new_keys_loads_with_defaults(tmp_path):
    session = QueueSession(tmp_path / "queue.json")
    with session:
        session.save(SessionState([make_clip(tmp_path)], JobSettings(hint_quality=0.6), [], None))
        payload = json.loads(session.path.read_text())
        for key in ("model_scale", "despill_color", "despill_method", "cutout_premultiplied"):
            payload["settings"].pop(key)
        payload["clips"][0].pop("settings", None)
        payload["clips"][0].pop("in_frame", None)
        session.path.write_text(json.dumps(payload))
        loaded = session.load()
    clip = loaded.clips[0]
    assert loaded.settings.model_scale == 1.0 and loaded.settings.despill_color == "auto"
    assert clip.settings == loaded.settings and clip.settings.hint_quality == 0.6
    assert clip.in_frame is None and clip.out_frame is None


@pytest.mark.parametrize("patch", [
    lambda p: p["settings"].update(model_scale=2.0),
    lambda p: p["settings"].update(despill_color="red"),
    lambda p: p["clips"][0].update(in_frame=-1),
    lambda p: p["clips"][0].update(in_frame=9, out_frame=2),
    lambda p: p["clips"][0].update(in_frame="3"),
    lambda p: p["clips"][0]["settings"].update(despill_method="median"),
])
def test_invalid_new_values_reject_session(tmp_path, patch):
    session = QueueSession(tmp_path / "queue.json")
    with session:
        session.save(SessionState([make_clip(tmp_path, settings=JobSettings())], JobSettings(), [], None))
        payload = json.loads(session.path.read_text())
        patch(payload)
        session.path.write_text(json.dumps(payload))
        with pytest.raises(SessionLoadError):
            session.load()


def test_queue_file_round_trip_and_relative_globals(tmp_path):
    clips = [make_clip(tmp_path, "a.mov", settings=JobSettings(model_scale=0.5, cutout_premultiplied=True),
                       in_frame=2, out_frame=8),
             make_clip(tmp_path, "b.mov")]
    state = SessionState(clips, JobSettings(output_parent=str(tmp_path / "renders")), [], None)
    path = tmp_path / "q" / "queue.json"
    export_queue_file(path, state)
    loaded = load_queue_file(path)
    assert loaded.clips[0].settings.model_scale == 0.5
    assert loaded.clips[0].settings.cutout_premultiplied is True
    assert (loaded.clips[0].in_frame, loaded.clips[0].out_frame) == (2, 8)
    assert loaded.clips[1].settings == loaded.settings  # None exports as the defaults
    payload = json.loads(path.read_text())
    payload["settings"]["output_parent"] = "renders"
    for row in payload["clips"]:
        row.pop("settings", None)
    path.write_text(json.dumps(payload))
    again = load_queue_file(path)
    assert again.settings.output_parent == str(path.parent / "renders")
    assert again.clips[0].settings.output_parent == again.settings.output_parent
    payload["clips"][0]["settings"] = {"model_scale": 0.1}
    path.write_text(json.dumps(payload))
    with pytest.raises(SessionLoadError):
        load_queue_file(path)


# --- runner ------------------------------------------------------------------

def test_runner_uses_each_clips_own_settings(monkeypatch, tmp_path):
    from gui import runner
    app = QApplication.instance() or QApplication([])
    script = tmp_path / "stub.py"
    script.write_text("pass\n")
    seen = {}

    def fake_args(clip, settings, output):
        seen[clip.name] = (settings, output)
        return [str(script)]

    monkeypatch.setattr(runner, "python_exe", lambda: sys.executable)
    monkeypatch.setattr(runner, "infer_args", fake_args)
    defaults = JobSettings(temp_dir=str(tmp_path / "scratch"), output_parent=str(tmp_path / "renders"))
    own = make_clip(tmp_path, "own.mov", settings=JobSettings(model_scale=0.5, output_parent="/elsewhere",
                                                              temp_dir="/ignored"))
    plain = make_clip(tmp_path, "plain.mov")
    pending = iter([own, plain])
    obj = runner.QueueRunner()
    ended = []
    obj.finished.connect(lambda: ended.append(True))
    obj.start(lambda: next(pending, None), defaults)
    deadline = time.monotonic() + 10
    while not ended and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert ended and own.status == DONE and plain.status == DONE
    assert seen["own"][0].model_scale == 0.5
    assert seen["plain"][0].model_scale == 1.0
    for name in seen:  # app-level folders always come from the defaults
        assert str(tmp_path / "scratch") in seen[name][0].temp_dir
        assert str(seen[name][1]).startswith(str(tmp_path / "renders"))


def test_runner_fails_clip_with_invalid_range_and_continues(monkeypatch, tmp_path):
    from gui import runner
    app = QApplication.instance() or QApplication([])
    script = tmp_path / "stub.py"
    script.write_text("pass\n")
    monkeypatch.setattr(runner, "python_exe", lambda: sys.executable)
    real = runner.infer_args
    monkeypatch.setattr(runner, "infer_args",
                        lambda c, s, o: real(c, s, o)[:0] + [str(script)] if not (c.in_frame or 0) > (c.out_frame or 10**9)
                        else real(c, s, o))
    bad = make_clip(tmp_path, "bad.mov", in_frame=5, out_frame=1)
    good = make_clip(tmp_path, "good.mov")
    pending = iter([bad, good])
    obj = runner.QueueRunner()
    ended = []
    obj.finished.connect(lambda: ended.append(True))
    obj.start(lambda: next((c for c in (bad, good) if c.status == QUEUED), None),
              JobSettings(temp_dir=str(tmp_path / "t")))
    deadline = time.monotonic() + 10
    while not ended and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert bad.status == "Failed" and "Invalid" in bad.detail and good.status == DONE


# --- window: per-clip panel, inspector, undo ------------------------------------

@pytest.fixture
def window(tmp_path, monkeypatch):
    from gui.gpu import GpuMonitor
    from gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    previous = (app.organizationName(), app.applicationName())
    app.setOrganizationName("CorridorKey-ClipSettings-Tests")
    app.setApplicationName(tmp_path.name)
    QSettings().clear()
    monkeypatch.setattr(GpuMonitor, "_poll", lambda self: None)
    w = MainWindow(session_path=tmp_path / "app-data/queue.json")
    try:
        yield w
    finally:
        w.close()
        app.processEvents()
        QSettings().clear()
        app.setOrganizationName(previous[0])
        app.setApplicationName(previous[1])


def add_clips(window, tmp_path, *names):
    clips = []
    for name in names:
        clip = make_clip(tmp_path, name)
        clip.settings = resolve_settings(None, window.settings.defaults())
        clips.append(clip)
    window.queue.add(clips)
    return clips


def pick(box, data):
    box.setCurrentIndex(box.findData(data))


def test_panel_loads_selected_clip_and_edits_only_selected(window, tmp_path):
    a, b = add_clips(window, tmp_path, "a.mov", "b.mov")
    b.settings.model_scale = 0.5
    window.queue.select(a)
    assert window.settings.model_scale.currentData() == 1.0
    assert "a" in window.settings.target_label.text()
    pick(window.settings.model_scale, 0.6667)
    assert a.settings.model_scale == 0.6667 and b.settings.model_scale == 0.5
    assert window.settings.defaults().model_scale == 1.0
    window.queue.select(b)
    assert window.settings.model_scale.currentData() == 0.5
    # Multi-selection: one edit changes only that field, in every selected clip.
    a.settings.hint_quality = 0.3
    window.queue.selectAll()
    assert "2 clips" in window.settings.target_label.text()
    pick(window.settings.despill_color, "blue")
    assert a.settings.despill_color == b.settings.despill_color == "blue"
    assert a.settings.model_scale == 0.6667 and b.settings.model_scale == 0.5
    assert a.settings.hint_quality == 0.3


def test_no_selection_edits_defaults_and_new_clips_copy_them(window, tmp_path):
    window.queue.clearSelection()
    assert window.settings.target_label.text() == "Defaults for new clips"
    pick(window.settings.despill_method, "min")
    assert window.settings.defaults().despill_method == "min"
    assert json.loads(QSettings().value("job"))["despill_method"] == "min"
    media = tmp_path / "new.mov"
    media.write_bytes(b"x")
    window.add_paths([media])
    clip = window.queue.clips()[0]
    assert clip.settings.despill_method == "min"
    pick(window.settings.despill_method, "max")  # clip is now selected: defaults untouched
    assert clip.settings.despill_method == "max"
    assert window.settings.defaults().despill_method == "min"


def test_running_clip_is_locked(window, tmp_path):
    (a,) = add_clips(window, tmp_path, "a.mov")
    window.queue.select(a)
    a.status = RUNNING
    window._show_selection()
    assert not window.settings._sections.isEnabled()
    pick(window.settings.despill_color, "green")
    assert a.settings.despill_color == "auto"


def test_scratch_and_output_folder_are_global(window, tmp_path):
    a, b = add_clips(window, tmp_path, "a.mov", "b.mov")
    window.queue.select(a)
    window.settings.temp_dir.setText(str(tmp_path / "scratch"))
    assert window.settings.defaults().temp_dir == str(tmp_path / "scratch")
    window.queue.select(b)
    assert window.settings.temp_dir.text() == str(tmp_path / "scratch")


def test_copy_to_all_reset_and_undo(window, tmp_path):
    a, b = add_clips(window, tmp_path, "a.mov", "b.mov")
    window.queue.select(a)
    pick(window.settings.model_scale, 0.5)
    window.settings.copy_all_button.click()
    assert b.settings.model_scale == 0.5
    window.undo_stack.undo()
    assert b.settings.model_scale == 1.0 and a.settings.model_scale == 0.5
    window.settings.reset_button.click()
    assert a.settings.model_scale == 1.0
    assert window.settings.model_scale.currentData() == 1.0


def test_undo_redo_of_settings_change_with_coalescing(window, tmp_path):
    (a,) = add_clips(window, tmp_path, "a.mov")
    window.queue.select(a)
    for value in (0.1, 0.2, 0.3, 0.4):  # a slider drag
        window.settings.despill.setValue(value)
    assert a.settings.despill_strength == 0.4
    assert window.undo_stack.count() == 1
    window.undo_stack.undo()
    assert a.settings.despill_strength == 0.5
    assert window.settings.despill.value() == 0.5
    window.undo_stack.redo()
    assert a.settings.despill_strength == 0.4
    assert window.settings.despill.value() == 0.4
    # Different controls do not merge.
    pick(window.settings.despill_color, "blue")
    assert window.undo_stack.count() == 2
    # The session was saved with each step.
    saved = json.loads(window.session.path.read_text())
    assert saved["clips"][0]["settings"]["despill_color"] == "blue"


def test_undo_of_defaults_change(window):
    window.queue.clearSelection()
    pick(window.settings.model_scale, 0.5)
    assert window.settings.defaults().model_scale == 0.5
    window.undo_stack.undo()
    assert window.settings.defaults().model_scale == 1.0
    assert window.settings.model_scale.currentData() == 1.0
    assert json.loads(QSettings().value("job"))["model_scale"] == 1.0


def test_inspector_in_out_and_undo(window, tmp_path, monkeypatch):
    from gui.main_window import EditCommand
    monkeypatch.setattr(EditCommand, "MERGE_WINDOW", -1)  # keep each edit a separate step
    (a,) = add_clips(window, tmp_path, "a.mov")
    window.queue.select(a)
    box = window.clip_box
    window.viewer._count, window.viewer._index = 100, 41
    box.set_in_button.click()
    assert a.in_frame == 41 and box.in_spin.value() == 42
    window.viewer._index = 59
    box.set_out_button.click()
    assert (a.in_frame, a.out_frame) == (41, 59)
    box.in_spin.setValue(80)  # past Out: Out follows
    assert a.in_frame == 79 and a.out_frame == 79
    window.undo_stack.undo()
    assert (a.in_frame, a.out_frame) == (41, 59)
    assert box.in_spin.value() == 42 and box.out_spin.value() == 60
    window.undo_stack.undo()
    window.undo_stack.undo()
    assert (a.in_frame, a.out_frame) == (None, None)
    assert box.in_spin.specialValueText() == "Start" and box.in_spin.value() == 0
    window.undo_stack.redo()
    assert a.in_frame == 41
    # No provider value, no change.
    window.viewer._count = 0
    box.set_out_button.click()
    assert a.out_frame is None


def test_inspector_hint_and_camera_undo(window, tmp_path, monkeypatch):
    from gui.main_window import EditCommand
    monkeypatch.setattr(EditCommand, "MERGE_WINDOW", -1)
    (a,) = add_clips(window, tmp_path, "a.mov")
    window.queue.select(a)
    box = window.clip_box
    pick(box.input_color, "apple_log2_awg2")
    assert a.input_color_space == "apple_log2_awg2"
    pick(box.kind, "first_frame")
    box.path.setText(str(tmp_path / "hint.png"))
    assert a.hint_kind == "first_frame" and a.hint_path == tmp_path / "hint.png"
    window.undo_stack.undo()  # the typed path
    assert a.hint_path is None and a.hint_kind == "first_frame"
    window.undo_stack.undo()
    assert a.hint_kind == "none"
    window.undo_stack.undo()
    assert a.input_color_space == "legacy"
    assert box.input_color.currentData() == "legacy"


def test_queue_import_clears_undo_and_keeps_clip_settings(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    (a,) = add_clips(window, tmp_path, "a.mov")
    window.queue.select(a)
    pick(window.settings.model_scale, 0.5)
    assert window.undo_stack.canUndo()
    path = tmp_path / "exported.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    window.export_queue()
    window.import_queue()
    assert not window.undo_stack.canUndo()
    assert window.queue.clips()[0].settings.model_scale == 0.5


def test_panel_custom_model_scale_survives_round_trip(window):
    window.settings.load(JobSettings(model_scale=0.75))
    assert window.settings.settings().model_scale == 0.75
    window.settings.load(JobSettings(model_scale=0.5))
    assert window.settings.model_scale.count() == 3
    assert window.settings.settings().model_scale == 0.5
    window.settings.load(JobSettings(outputs=["alpha"]))
    assert not window.settings.cutout_alpha.isEnabled()
    window.settings.load(JobSettings(outputs=["cutout"]))
    assert window.settings.cutout_alpha.isEnabled()


# --- reference-frame hint ---------------------------------------------------------

def hinted(tmp_path, **kw):
    return make_clip(tmp_path, hint_kind="first_frame", hint_path=tmp_path / "m.png", **kw)


def test_hint_frame_arg_and_range_validation(tmp_path):
    assert "--hint_frame" not in args_for(hinted(tmp_path))
    args = args_for(hinted(tmp_path, hint_frame=7))
    assert args[args.index("--hint_frame") + 1] == "7"
    # Inside In/Out.
    args = args_for(hinted(tmp_path, in_frame=5, out_frame=9, hint_frame=9))
    assert "--hint_frame" in args
    for bad in (4, 10):
        with pytest.raises(ValueError, match="outside the rendered range"):
            args_for(hinted(tmp_path, in_frame=5, out_frame=9, hint_frame=bad))
    # Quick-test range.
    quick = JobSettings(num_frames=20)
    assert "--hint_frame" in args_for(hinted(tmp_path, hint_frame=19), quick)
    with pytest.raises(ValueError, match="outside the rendered range"):
        args_for(hinted(tmp_path, hint_frame=20), quick)
    for mode in ("middle", "random_middle"):
        with pytest.raises(ValueError, match="Set In/Out"):
            args_for(hinted(tmp_path, hint_frame=3), JobSettings(num_frames=20, start_mode=mode))
    # With In/Out the quick-test start mode is irrelevant.
    assert "--hint_frame" in args_for(hinted(tmp_path, in_frame=2, hint_frame=3),
                                      JobSettings(num_frames=20, start_mode="middle"))
    # Only meaningful for a reference-frame matte.
    assert "--hint_frame" not in args_for(make_clip(tmp_path, hint_frame=3))
    with pytest.raises(ValueError):
        args_for(hinted(tmp_path, hint_frame=-1))


def test_hint_frame_session_round_trip_and_validation(tmp_path):
    a = hinted(tmp_path, hint_frame=11)
    b = make_clip(tmp_path, "b.mov")
    session = QueueSession(tmp_path / "queue.json")
    with session:
        session.save(SessionState([a, b], JobSettings(), [], None))
        loaded = session.load()
    payload = json.loads((tmp_path / "queue.json").read_text())
    rows = payload["clips"]
    assert [c.hint_frame for c in loaded.clips] == [11, None]
    assert rows[0]["hint_frame"] == 11 and "hint_frame" not in rows[1]
    for value in (-1, "3", True):
        rows[0]["hint_frame"] = value
        (tmp_path / "bad.json").write_text(json.dumps(payload))
        with pytest.raises((SessionLoadError, ValueError)):
            with QueueSession(tmp_path / "bad.json") as bad:
                bad.load()


def test_inspector_hint_frame_row_and_undo(window, tmp_path, monkeypatch):
    from gui.main_window import EditCommand
    monkeypatch.setattr(EditCommand, "MERGE_WINDOW", -1)
    (a,) = add_clips(window, tmp_path, "a.mov")
    window.queue.select(a)
    box = window.clip_box
    assert box.kind.itemText(box.kind.findData("first_frame")) == "Reference-frame matte"
    assert box.hint_spin.specialValueText() == "First" and box.hint_spin.value() == 0
    assert not box.hint_spin.isEnabled() and not box.set_hint_button.isEnabled()
    pick(box.kind, "first_frame")
    assert not box.hint_spin.isEnabled()  # no matte path yet
    box.path.setText(str(tmp_path / "hint.png"))
    assert box.hint_spin.isEnabled() and box.set_hint_button.isEnabled()
    window.viewer._count, window.viewer._index = 100, 41
    box.set_hint_button.click()
    assert a.hint_frame == 41 and box.hint_spin.value() == 42
    box.hint_spin.setValue(0)
    assert a.hint_frame is None
    window.undo_stack.undo()
    assert a.hint_frame == 41 and box.hint_spin.value() == 42
    pick(box.kind, "video")
    assert not box.hint_spin.isEnabled()
