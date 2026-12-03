from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from corridorkey.outputs import OutputTransaction
from gui.clips import Clip, find_outputs, output_dir_for
from gui.main_window import MainWindow


def _window_for_parent(output_parent: Path):
    settings = SimpleNamespace(output_parent=str(output_parent))
    return SimpleNamespace(settings=SimpleNamespace(settings=lambda: settings))


def test_unowned_custom_legacy_output_is_not_assigned_to_same_named_source(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    first_source = tmp_path / "first" / "shot.mov"
    second_source = tmp_path / "second" / "shot.mov"
    first_source.parent.mkdir()
    second_source.parent.mkdir()
    first_source.touch()
    second_source.touch()
    legacy = shared / "out_shot"
    legacy.mkdir()
    (legacy / "shot_fg.mp4").write_bytes(b"render belonging to first source")

    clip = Clip(second_source, second_source, False)
    target = output_dir_for(clip, str(shared))
    assert target != legacy
    assert not find_outputs(clip, target)

    discovered = MainWindow._output_dir(_window_for_parent(shared), clip)

    assert discovered == target
    assert not find_outputs(clip, discovered)


def test_custom_source_owned_output_remains_discoverable(tmp_path):
    shared = tmp_path / "shared"
    source = tmp_path / "camera" / "shot.mov"
    source.parent.mkdir()
    source.touch()
    legacy = shared / "out_shot"
    tx = OutputTransaction(legacy, source, "shot")
    (tx.stage / "shot_fg.mp4").write_bytes(b"source-owned render")
    tx.commit({"outputs": {"fg": {"path": "shot_fg.mp4"}}}, expected_frames=1)

    clip = Clip(source, source, False)
    assert output_dir_for(clip, str(shared)) == legacy
    assert MainWindow._output_dir(_window_for_parent(shared), clip) == legacy
