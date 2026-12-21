"""Every unsupported combination is an error with a clear message; supported ones resolve as documented.
CPU only: reads models.json and the weight files' headers (the files must exist)."""
import functools
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

import infer
from corridorkey_respill import options


def make_video(path, w, h, frames=2):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
    for _ in range(frames):
        vw.write(np.full((h, w, 3), 90, np.uint8))
    vw.release()
    return str(path)


def make_frames(path, w, h):
    Path(path).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(Path(path) / "f_0000.png"), np.full((h, w, 3), 90, np.uint8))
    return str(path)


@functools.lru_cache(None)
def inputs() -> dict:
    d = Path(tempfile.mkdtemp(prefix="ck_options_"))
    return {"hd": make_video(d / "hd.mp4", 1920, 1080), "small": make_video(d / "small.mp4", 800, 600),
            "square1024": make_frames(d / "sq1024", 1024, 1024), "wide1025": make_frames(d / "w1025", 1025, 576)}


def plan(*argv, clip="hd"):
    args = infer.build_parser().parse_args(["--input", inputs()[clip], "--output_dir", "out", *argv])
    return options.resolve(args)


REFUSED = [
    (["--arch", "gf", "--hint", "none"], "GreenFormer needs a hint on every frame"),
    (["--arch", "gf", "--hint", "first-frame", "--hint_first_frame", "m.png"], "first-frame matte"),
    (["--arch", "gf", "--hint_first_frame", "m.png"], "first-frame matte"),
    (["--arch", "gf", "--fit", "native"], "only runs at its own square size"),
    (["--arch", "gf", "--hint_quality", "0.5"], "no hint-quality input"),
    (["--arch", "gf", "--carry_hint_quality", "0.9"], "no hint-quality input"),
    (["--arch", "gf", "--no_carry_hint"], "no temporal windows"),
    (["--arch", "gf", "--hann_chunk", "8"], "frame by frame"),
    (["--arch", "gf", "--low_vram"], "no low-VRAM mode"),
    (["--arch", "gf", "--stage2_batch", "2"], "no stage 2"),
    (["--model", "stock", "--respill", "black"], "no N / G heads"),
    (["--model", "stock", "--save_parts"], "no N / G heads"),
    (["--model", "stock", "--fit", "square"], "stock weights run as upstream"),
    (["--fit", "square", "--despill_strength", "0.5"], "despill it twice"),
    (["--fit", "square", "--hint", "key", "--hint_video", "h.mp4"], "takes no matte"),
    (["--fit", "square", "--hint", "video"], "needs --hint_video"),
    (["--fit", "square", "--hint", "first-frame"], "needs --hint_first_frame"),
    (["--fit", "square", "--hint", "first-frame", "--hint_first_frame", "m.png", "--hint_video", "h.mp4"],
     "pass --hint video"),
    (["--fit", "square", "--screen", "blue"], "only applies to --hint key"),
    (["--fit", "square", "--hint", "key", "--screen", "purple"], "expected green, blue"),
    (["--fit", "square", "--hint", "key", "--hint_grow", "3"], "edit your own matte"),
    (["--fit", "square", "--hint_invert"], "edit your own matte"),
    (["--fit", "square", "--hint", "video", "--hint_video", "h.mp4", "--hint_blur", "-1"], "must be >= 0"),
    (["--fit", "square", "--outputs", "alpha", "hint"], "there is no hint"),
    (["--fit", "square", "--outputs", "alpha", "matte"], "unsupported --outputs"),
    (["--fit", "square", "--respill", "#000000"], "use --respill black"),
    (["--fit", "square", "--respill", "black", "black"], "twice"),
    (["--fit", "square", "--respill", "purple"], "expected auto, black"),
    (["--fit", "square", "--respill", "black", "--outputs", "alpha"], "add one of them"),
    (["--fit", "square", "--hint_quality", "0.5"], "needs a hint"),
    (["--fit", "square", "--hint", "key", "--hint_quality", "1.5"], "between 0 and 1"),
    (["--fit", "square", "--carry_hint", "--no_carry_hint"], "contradict"),
    (["--fit", "square", "--hint", "key", "--carry_hint_quality", "0.9"], "carry off"),
    (["--fit", "square", "--model_scale", "0.5"], "only applies to --fit native"),
    (["--weights", "weights/ck2-2048.safetensors", "--model", "ck2-2048"], "do not combine"),
    (["--model", "ck2-2048", "--arch", "ck2"], "do not combine"),
    (["--model", "ck2-2048", "--size", "1024"], "do not combine it with --model"),
    (["--weights", "weights/gf-1024.safetensors", "--size", "auto"], "do not combine it with --model"),
    (["--model", "nope"], "not in models.json"),
    (["--arch", "ck2", "--size", "512"], "no ck2 model of size 512; available: --size 1024 / 2048"),
]


@pytest.mark.parametrize("argv,message", REFUSED, ids=[" ".join(a) or "(no flags)" for a, _ in REFUSED])
def test_refused(argv, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        plan(*argv)


def test_defaults_ck2():
    assert plan().fit == "square" and plan("--fit", "native").fit_size is None
    p = plan("--fit", "square")
    assert (p.entry.id, p.arch, p.fit, p.fit_size, p.hint_mode, p.carry, p.despill_strength) == \
        ("ck2-2048", "ck2", "square", 2048, "none", True, 0.0)
    assert [r.tag for r in p.respill] == [""]


def test_hint_defaults_ck2():
    k = plan("--fit", "native", "--hint", "key")
    assert (k.hint_quality, k.carry, k.key.screen, k.fit_size) == (0.5, False, "auto", None)
    assert plan("--fit", "square", "--hint", "key", "--carry_hint").carry
    v = plan("--fit", "square", "--hint_video", "h.mp4")
    assert (v.hint_mode, v.hint_quality, v.carry) == ("video", 0.75, True)
    f = plan("--fit", "square", "--size", "1024", "--hint", "first-frame", "--hint_first_frame", "m.png",
             "--hint_grow", "-2")
    assert (f.entry.id, f.hint_quality, f.edit.grow) == ("ck2-1024", 0.95, -2.0)
    assert v.first_frame_quality is None and f.first_frame_quality is None
    assert "First Frame Hint Quality (fork)" not in v.settings()


def test_first_frame_matte_keeps_its_own_trust_next_to_a_hint_video():
    both = ("--fit", "square", "--hint_video", "h.mp4", "--hint_first_frame", "m.png")
    b = plan(*both)
    assert (b.hint_mode, b.hint_quality, b.first_frame_quality) == ("video+first-frame", 0.75, 0.95)
    assert b.settings()["First Frame Hint Quality (fork)"] == 0.95
    assert plan("--fit", "square", "--hint", "video", "--hint_video", "h.mp4",
                "--hint_first_frame", "m.png").first_frame_quality == 0.95
    e = plan(*both, "--hint_quality", "0.6")                  # an explicit value sets both
    assert (e.hint_quality, e.first_frame_quality) == (0.6, 0.6)
    s = plan("--model", "stock", "--hint_video", "h.mp4", "--hint_first_frame", "m.png")
    assert (s.hint_quality, s.first_frame_quality) == (0.95, 0.95)   # stock: upstream's single 0.95


def test_gf_defaults():
    p = plan("--arch", "gf", "--size", "1024")
    assert (p.entry.id, p.fit, p.fit_size, p.hint_mode, p.hint_quality) == ("gf-1024", "square", 1024, "key", None)
    assert plan("--arch", "gf", "--hint", "video", "--hint_video", "h.mp4").hint_mode == "video"


def test_stock_is_upstream():
    p = plan("--model", "stock", "--hint_first_frame", "m.png")
    assert (p.kind, p.fit, p.despill_strength, p.hint_quality, p.respill) == ("stock", "native", 0.5, 0.95, [])


def test_auto_size():
    assert plan().entry.id == "ck2-2048"                                    # 1920 x 1080: longer side > 1024
    assert plan(clip="small").entry.id == "ck2-1024"                        # 800 x 600
    assert plan(clip="square1024").entry.id == "ck2-1024"                   # 1024 x 1024: both sides <= 1024
    assert plan(clip="wide1025").entry.id == "ck2-2048"                     # 1025 x 576
    assert plan("--arch", "gf", clip="small").entry.id == "gf-1024"
    assert plan("--arch", "gf", "--size", "auto").entry.id == "gf-2048"
    assert plan("--size", "1024").entry.id == "ck2-1024"                    # an explicit size wins
    assert plan("--model", "ck2-2048", clip="small").entry.id == "ck2-2048"
    assert any("--size auto: input 800x600 (both sides <= 1024) -> the 1024 model" in n
               for n in plan(clip="small").notes)
    with pytest.raises(ValueError, match="pass --size 1024 / 2048"):
        options.resolve(infer.build_parser().parse_args(["--input", "missing.mp4", "--output_dir", "o"]))
    assert options.resolve(infer.build_parser().parse_args(
        ["--input", "missing.mp4", "--output_dir", "o", "--size", "2048"])).entry.id == "ck2-2048"


def test_respill_list():
    p = plan("--fit", "square", "--respill", "auto", "black", "#ff8800@0.5", "--outputs", "alpha", "fg", "cutout")
    assert [r.tag for r in p.respill] == ["", "black", "ff8800_s0.5"]


def test_missing_files_are_reported_first(tmp_path):
    from corridorkey_respill.options import OptionError, check_paths
    clip = make_video(tmp_path / "shot.mp4", 320, 240)
    args = infer.build_parser().parse_args(["--input", clip, "--output_dir", str(tmp_path / "o")])
    check_paths(args)                                              # everything there
    for flag in ("--input", "--hint_first_frame", "--hint_video"):
        bad = infer.build_parser().parse_args(["--input", clip, "--output_dir", "o", flag, str(tmp_path / "typo.mp4")])
        with pytest.raises(OptionError, match=f"{flag} .*typo.mp4: no such file"):
            check_paths(bad)
