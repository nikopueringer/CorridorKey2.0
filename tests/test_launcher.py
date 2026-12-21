"""The guided launcher (run_interactive.py) with scripted answers: the commands it would run must pass infer.py's
own checks and carry the chosen model, fit, hint and colours. No GPU: the run itself is replaced by a recorder."""
import sys
from pathlib import Path

import pytest

import infer
import recolor
import run_interactive
from corridorkey_respill import options
from test_options import make_video


def launch(monkeypatch, path, answers):
    it = iter(answers)

    def fake_input(prompt=""):
        try:
            return next(it)
        except StopIteration:
            raise AssertionError(f"launcher asked more than scripted: {prompt!r}")
    cmds = []

    class FakePopen:
        def __init__(self, cmd, **kw):
            cmds.append(cmd)
            self.stdout = iter(())
            self.returncode = 0

        def wait(self):
            return 0
    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(run_interactive.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(sys, "argv", ["run_interactive.py", str(path)])
    try:
        run_interactive.main()
    except SystemExit as e:
        assert e.code in (0, None)
    assert next(it, None) is None, "unused scripted answers"
    plans = [options.resolve(infer.build_parser().parse_args(c[2:])) for c in cmds if c[1].endswith("infer.py")]
    return cmds, plans


def test_single_ck2_key_respill(monkeypatch, tmp_path):
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    answers = ["", "1", "auto black #ff8800", "n",       # CK2 sized per clip, fit square, colours, no parts
               "2", "", "",                               # automatic key, screen auto, model-default quality
               "1 2", "",                                 # outputs alpha fg, video
               "2", "n", "3",                             # manual VRAM, no low-VRAM, 8/4 window
               "n", "y", ""]                              # no advanced, run, no further clip
    cmds, (p,) = launch(monkeypatch, clip, answers)
    assert (p.entry.id, p.fit, p.hint_mode, p.hint_quality, p.carry) == ("ck2-2048", "square", "key", 0.5, False)
    assert [r.tag for r in p.respill] == ["", "black", "ff8800"]
    assert cmds[0][cmds[0].index("--arch") + 1] == "ck2" and "--model" not in cmds[0]
    assert "--despill_strength" not in cmds[0] and cmds[0][cmds[0].index("--hann_chunk") + 1] == "8"
    assert "--output_format" not in cmds[0]                 # video, upstream's default


def test_single_gf_all_outputs(monkeypatch, tmp_path):
    clip = make_video(tmp_path / "shot.mp4", 800, 600)
    answers = ["2", "auto", "n",                          # GreenFormer sized per clip, colours, no parts
               "1", "2",                                  # automatic key (GreenFormer's first option), green
               "", "2", "2",                              # all four outputs, EXR, full float (no cutout question)
               "n", "y", ""]
    cmds, (p,) = launch(monkeypatch, clip, answers)
    assert (p.entry.id, p.arch, p.hint_mode, p.key.screen, p.despill_strength) == ("gf-1024", "gf", "key", "green", 0.0)
    assert not {"--hann_chunk", "--hint_quality", "--despill_strength", "--cutout_linear"} & set(cmds[0])
    c = cmds[0]
    assert c[c.index("--output_format") + 1] == "exr" and c[c.index("--exr_dtype") + 1] == "float"


def test_batch_gf_mixed_hints(monkeypatch, tmp_path):
    make_video(tmp_path / "a.mp4", 1920, 1080)
    make_video(tmp_path / "a_AlphaHint.mp4", 1920, 1080)
    make_video(tmp_path / "b.mp4", 640, 360)
    answers = ["2", "auto", "n",                          # GreenFormer sized per clip, colours, no parts
               "n",                                       # no matte edits
               "",                                        # screen auto for the keyed clip
               "1 2", "", "n", "y"]                       # outputs, video, no advanced, run the batch
    cmds, (pa, pb) = launch(monkeypatch, tmp_path, answers)
    assert pa.hint_mode == "video" and pb.hint_mode == "key"
    assert (pa.entry.id, pb.entry.id) == ("gf-2048", "gf-1024")          # each clip gets its own size


def test_single_stock_unchanged(monkeypatch, tmp_path):
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    answers = ["7",                                       # stock
               "1",                                       # no hint
               "1 3", "", "",                             # alpha + cutout, video, sRGB cutout
               "0.75",                                    # upstream's despill question
               "1", "n", "y", ""]
    cmds, (p,) = launch(monkeypatch, clip, answers)
    assert (p.kind, p.fit, p.hint_mode, p.despill_strength) == ("stock", "native", "none", 0.75)
    assert "--respill" not in cmds[0] and "--fit" not in cmds[0]


def make_parts(out_dir, clip, settings=None):
    """What infer.py --save_parts leaves in an output folder (empty frames: only the launcher reads the folders)."""
    for part in ("N", "G", "alpha"):
        d = out_dir / f"{clip}_parts_{part}_exr"
        d.mkdir(parents=True)
        (d / f"parts_{part}.00000.exr").write_bytes(b"")
    if settings:
        lines = ["CorridorKey v2 Inference Settings Log", "===================================="]
        lines += [f"{k}: {v}" for k, v in settings.items()]
        (out_dir / f"{clip}_settings.txt").write_text("\n".join(lines) + "\n")


def recolor_args(cmd):
    assert cmd[1].endswith("recolor.py")
    return recolor.build_parser().parse_args(cmd[2:])


def test_recolor_single_clip_as_earlier_run(monkeypatch, tmp_path):
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    make_parts(tmp_path / "out_shot", "shot", {"Input": clip, "FPS": "25.0", "Outputs": "alpha, cutout, fg",
                                               "Output Format": "exr", "EXR Pixel Type": "float",
                                               "Cutout Linear": "False"})
    answers = ["",                                        # new colours from the saved parts
               "black #ff8800",                           # colours
               "",                                        # outputs and format as the earlier run
               "y"]                                       # run
    cmds, plans = launch(monkeypatch, clip, answers)
    assert plans == [] and len(cmds) == 1                 # no network run
    a = recolor_args(cmds[0])
    assert a.parts == str(tmp_path / "out_shot" / "shot") and a.output_dir == str(tmp_path / "out_shot")
    assert (a.respill, a.outputs, a.output_format, a.exr_dtype, a.fps) == (
        ["black", "#ff8800"], ["fg", "cutout"], "exr", "float", 25.0)


def test_recolor_output_folder_without_settings(monkeypatch, tmp_path):
    make_parts(tmp_path / "out_shot", "shot")
    answers = ["auto", "grey",                            # auto is refused (the earlier run wrote it); grey
               "1 3", "",                                 # outputs fg + checker, video (no cutout question)
               "",                                        # frame rate: no settings file, default 24
               "y"]
    cmds, plans = launch(monkeypatch, tmp_path / "out_shot", answers)
    a = recolor_args(cmds[0])
    assert (a.parts, a.respill, a.outputs, a.output_format, a.fps) == (
        str(tmp_path / "out_shot" / "shot"), ["grey"], ["fg", "checker"], "video", 24.0)


def test_recolor_declined_runs_the_network(monkeypatch, tmp_path):
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    make_parts(tmp_path / "out_shot", "shot")
    answers = ["2",                                       # run the network again
               "", "1", "auto", "y",                      # CK2 sized per clip, square, colours, save parts again
               "1",                                       # no hint
               "1 2", "", "1", "n", "y", ""]              # outputs, video, auto VRAM, no advanced, run, no more
    cmds, (p,) = launch(monkeypatch, clip, answers)
    assert len(cmds) == 1 and p.save_parts and p.entry.id == "ck2-2048"


def test_recolor_batch_only_clips_with_parts(monkeypatch, tmp_path):
    make_video(tmp_path / "a.mp4", 1920, 1080)
    make_video(tmp_path / "b.mp4", 640, 360)
    make_parts(tmp_path / "out_a", "a", {"FPS": "29.97", "Outputs": "alpha, checker, cutout, fg",
                                         "Output Format": "video", "Cutout Linear": "True"})
    answers = ["", "hsk:0.6,0.8,1", "", "y"]              # new colours, colour, as the earlier run, run
    cmds, plans = launch(monkeypatch, tmp_path, answers)
    assert plans == [] and len(cmds) == 1                 # b has no parts: nothing to recolour
    a = recolor_args(cmds[0])
    assert (a.parts, a.outputs, a.output_format, a.cutout_linear, a.fps) == (
        str(tmp_path / "out_a" / "a"), ["fg", "cutout", "checker"], "video", True, 29.97)


def test_colours_with_alpha_only_get_fg(monkeypatch, tmp_path, capsys):
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    answers = ["", "1", "auto black", "n",               # CK2 sized per clip, square, colours, no parts
               "1",                                       # no hint
               "1", "",                                   # alpha only, video
               "1", "n", "y", ""]
    cmds, (p,) = launch(monkeypatch, clip, answers)
    assert p.outputs == {"alpha", "fg"} and "adding fg" in capsys.readouterr().out


def test_incomplete_parts_are_not_offered(monkeypatch, tmp_path, capsys):
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    make_parts(tmp_path / "out_shot", "shot")
    for f in (tmp_path / "out_shot" / "shot_parts_G_exr").iterdir():
        f.unlink()                                        # an interrupted run: no G frames
    answers = ["", "1", "auto", "y", "1", "1 2", "", "1", "n", "y", ""]   # straight to the usual questions
    cmds, (p,) = launch(monkeypatch, clip, answers)
    assert len(cmds) == 1 and "no G frames" in capsys.readouterr().out


def test_older_parts_are_offered_with_a_note(monkeypatch, tmp_path, capsys):
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    make_parts(tmp_path / "out_shot", "shot", {"FPS": "25.0", "Outputs": "alpha, fg", "Output Format": "video",
                                               "Cutout Linear": "False", "Save Parts": "False"})
    cmds, plans = launch(monkeypatch, clip, ["", "black", "", "y"])
    assert plans == [] and len(cmds) == 1 and "did not save parts" in capsys.readouterr().out


def test_custom_output_parent_is_searched(monkeypatch, tmp_path):
    make_parts(tmp_path / "renders" / "out_shot", "shot")
    cmds, plans = launch(monkeypatch, tmp_path / "renders", ["grey", "1", "2", "1", "y"])  # fg, EXR half
    a = recolor_args(cmds[0])
    assert a.parts == str(tmp_path / "renders" / "out_shot" / "shot") and a.output_format == "exr"


def test_printed_commands_can_be_pasted():
    import shlex
    import subprocess
    cmd = ["python", "infer.py", "--input", "/clips/my shot (v2).mp4", "--respill", "#ff8800", "it's", ""]
    assert shlex.split(run_interactive.format_command(cmd, windows=False)) == cmd
    win = run_interactive._windows_arg
    for arg in ["C:\\a b\\", 'say "hi"', "", "a\tb", "plain", "#ff8800"]:   # list2cmdline's own cases
        assert win(arg) == subprocess.list2cmdline([arg])
    assert win("E:\\R&D\\shot.mp4") == '"E:\\R&D\\shot.mp4"'               # cmd would split at &
    assert win("a|b") == '"a|b"' and win("(1)") == '"(1)"' and win("x^y") == '"x^y"'


def test_hint_image_is_a_first_frame_matte(monkeypatch, tmp_path):
    import cv2
    import numpy as np
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    cv2.imwrite(str(tmp_path / "shot_AlphaHint.png"), np.full((1080, 1920), 255, np.uint8))
    answers = ["", "1", "auto", "n",                      # CK2 sized per clip, square, colours, no parts
               "",                                        # use the image as the first-frame hint
               "n", "", "",                               # no matte edits, model-default trust, carry 0.95
               "1 2", "", "1", "n", "y", ""]
    cmds, (p,) = launch(monkeypatch, clip, answers)
    assert p.hint_mode == "first-frame" and "--hint_video" not in cmds[0]
    gf_answers = ["2", "auto", "n",                       # GreenFormer: the image is not used
                  "1", "",                                # automatic key, screen auto
                  "1 2", "", "n", "y", ""]
    cmds, (p,) = launch(monkeypatch, clip, gf_answers)
    assert p.hint_mode == "key"


def test_folder_without_clips_stops_before_any_question(monkeypatch, tmp_path):
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail(f"asked {prompt!r}"))
    monkeypatch.setattr(sys, "argv", ["run_interactive.py", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        run_interactive.main()
    assert e.value.code == 1


def _registry_without(tmp_path, monkeypatch, missing_ids):
    """The frozen registry with the given models' files pointing nowhere (and every other file present)."""
    import json
    from corridorkey_respill import registry as R
    data = json.loads(R.REGISTRY.read_text())
    for m in data["models"]:
        f = tmp_path / "weights" / Path(m["file"]).name
        f.parent.mkdir(exist_ok=True)
        if m["id"] not in missing_ids:
            f.write_bytes(b"x")
        m["file"] = str(f)
    reg = tmp_path / "models.json"
    reg.write_text(json.dumps(data))
    monkeypatch.setattr(R, "REGISTRY", reg)


@pytest.mark.real_weights_check
def test_missing_model_stops_after_the_model_question(monkeypatch, tmp_path, capsys):
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    _registry_without(tmp_path, monkeypatch, {"gf-2048"})
    it = iter(["5"])                                     # gf-2048 itself (after two per-clip options and the CK2s)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))
    monkeypatch.setattr(sys, "argv", ["run_interactive.py", str(clip)])
    with pytest.raises(SystemExit) as e:
        run_interactive.main()
    out = capsys.readouterr().out
    assert e.value.code == 1 and "download_weights.py --fork_models gf-2048" in out


@pytest.mark.real_weights_check
def test_missing_size_only_warns_when_chosen_per_clip(monkeypatch, tmp_path, capsys):
    clip = make_video(tmp_path / "shot.mp4", 1920, 1080)
    _registry_without(tmp_path, monkeypatch, {"ck2-1024"})
    answers = ["", "1", "auto", "n", "1", "1 2", "", "1", "n", "y", ""]
    cmds, (p,) = launch(monkeypatch, clip, answers)
    assert p.entry.id == "ck2-2048" and "Clips that need the missing size will fail" in capsys.readouterr().out


@pytest.fixture(autouse=True)
def _no_colour(monkeypatch):
    monkeypatch.setattr(run_interactive.os, "system", lambda *_: 0)
