#!/usr/bin/env python3
"""New respill colours from saved parts, without running the network.

infer.py --save_parts writes, next to the usual outputs, three scene-linear EXR sequences per clip:
    <clip>_parts_N_exr       N, the foreground with the screen's light removed
    <clip>_parts_G_exr       G, the foreground with the screen's light turned neutral grey
    <clip>_parts_alpha_exr   the matte (for cutout / checker)
Any colour m is then FG(m) = N + m * (G - N) per pixel, in linear light. This writes the same files infer.py would
have written for that colour (<clip>_fg_<colour>, <clip>_cutout_<colour>, ...), through the same renderers, so the
results match a direct run up to the precision the parts were saved in (--exr_dtype of that run).

  python recolor.py --parts out/shot --respill black '#ff8800' hsk:0.6,0.8,1 --output_dir out/recolor \
      --outputs fg cutout --output_format exr
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from corridorkey import runtime as RT  # noqa: E402
from corridorkey.video_io import WriterConfig, find_ffmpeg, make_checker, require_ffmpeg  # noqa: E402
from corridorkey_respill import encoding as enc  # noqa: E402
from corridorkey_respill.light import apply_light, parse_respill_list  # noqa: E402
from corridorkey_respill.outputs import open_writers, output_suffixes  # noqa: E402
from corridorkey_respill.progress import FrameCount, line_by_line, phase  # noqa: E402
from corridorkey_respill.settings_file import read_settings  # noqa: E402


def _frames(prefix: str, part: str) -> list[str]:
    d = f"{prefix}_parts_{part}_exr"
    files = sorted(glob.glob(os.path.join(d, "*.exr")))
    if not files:
        raise SystemExit(f"no EXR frames in {d} (run infer.py with --save_parts)")
    return files


def _read(path: str, rgb: bool) -> torch.Tensor:
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit(f"cannot read {path}")
    im = im.astype(np.float32)
    if rgb:
        return torch.from_numpy(np.ascontiguousarray(im[..., :3][..., ::-1].transpose(2, 0, 1)))[None]
    return torch.from_numpy(im if im.ndim == 2 else im[..., 0])[None, None]


def clip_fps(prefix: str, warn: bool = True) -> float:
    """The clip's frame rate from the infer.py run's <clip>_settings.txt next to the parts; 24 without one."""
    try:
        return float(read_settings(prefix + "_settings.txt")["FPS"])
    except (KeyError, ValueError):
        if warn:
            print("  no frame rate in the run's settings file: video outputs at 24 fps (--fps sets another)")
        return 24.0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", required=True, help="the clip's prefix: <output_dir>/<clip> of the infer.py run")
    ap.add_argument("--respill", nargs="+", required=True,
                    help="black | grey | '#rrggbb[@strength]' | r,g,b | hsk:hue,sat,strength")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--outputs", nargs="+", default=["fg"], choices=("fg", "cutout", "checker"))
    ap.add_argument("--output_format", choices=("exr", "video"), default="exr")
    ap.add_argument("--exr_dtype", choices=("half", "float"), default="half")
    ap.add_argument("--cutout_linear", action="store_true")
    ap.add_argument("--fps", type=float, default=None,
                    help="frame rate of video outputs. Default: the clip's, from <parts>_settings.txt (else 24)")
    ap.add_argument("--ffmpeg_bin", default="ffmpeg")
    return ap


def main():
    line_by_line()
    ap = build_parser()
    a = ap.parse_args()
    try:
        respill = parse_respill_list(a.respill)
    except ValueError as e:
        ap.error(str(e))
    if any(r.auto for r in respill):
        ap.error("auto is the despilled foreground infer.py already wrote (<clip>_fg); the parts hold N and G only")
    for r in respill:
        print(f"respill: {r.describe()}")
        for w in r.warnings():
            print(f"  [WARNING] {w}")
    if a.fps is None:
        a.fps = clip_fps(a.parts, warn=a.output_format == "video")
    a.ffmpeg_bin = find_ffmpeg(a.ffmpeg_bin)
    if a.output_format == "video":
        require_ffmpeg(a.ffmpeg_bin)
    outputs = set(a.outputs)
    nf, gf = _frames(a.parts, "N"), _frames(a.parts, "G")
    af = _frames(a.parts, "alpha") if outputs & {"cutout", "checker"} else [None] * len(nf)
    if not len(nf) == len(gf) == len(af):
        raise SystemExit(f"part sequences differ in length: N {len(nf)}, G {len(gf)}, alpha {len(af)}")
    clip = os.path.basename(os.path.normpath(a.parts))
    H, W = _read(nf[0], True).shape[-2:]
    os.makedirs(a.output_dir, exist_ok=True)
    meta = {"model_native_hw": (H, W), "output_hw": (H, W), "pad": (0, 0, 0, 0), "despill_strength": 0.0,
            "cutout_linear": a.cutout_linear}
    cfg = SimpleNamespace(outputs=outputs, respill=respill, save_parts=False, output_format=a.output_format,
                          exr_dtype=a.exr_dtype, cutout_linear=a.cutout_linear)
    render = RT._render_predictions_exr_torch if a.output_format == "exr" else RT._render_predictions_torch
    checker = torch.from_numpy(make_checker(H, W))
    writers = {}
    try:
        open_writers(writers, cfg, output_suffixes(0.0), a.output_dir, clip, a.fps, (W, H),
                     WriterConfig(ffmpeg_bin=a.ffmpeg_bin))
        phase(f"Recolouring {len(nf)} frames...")
        count = FrameCount(len(nf))
        for i, (pn, pg, pa) in enumerate(zip(nf, gf, af)):
            n, g = _read(pn, True), _read(pg, True)
            alpha = _read(pa, False) if pa else torch.ones(1, 1, H, W)
            for r in respill:
                logits = torch.cat([alpha, enc.linear_to_asinh(apply_light(n, g, r.m))], 1)
                for name, frames in render(meta, outputs, checker, logits).items():
                    writers[f"{name}_{r.tag}"].write_many(frames)
            count(i + 1)
        phase("Finishing the output files...")
    finally:
        for w in writers.values():
            w.release()
    phase(f"Done: {len(nf)} frames x {len(respill)} colour(s) written to {a.output_dir}")


if __name__ == "__main__":
    sys.exit(main())
