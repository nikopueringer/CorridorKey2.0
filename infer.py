#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path

import torch

from corridorkey.runtime import (
    InferenceConfig,
    RuntimePaths,
    WriterConfig,
    load_model,
    run_inference,
)
from corridorkey.video_io import find_ffmpeg, require_ffmpeg
from corridorkey_respill import options as respill_options
from corridorkey_respill import progress
from corridorkey_respill import registry as respill_registry
from corridorkey_respill.weights import WeightsError


def build_parser():
    ap = argparse.ArgumentParser(
        description="CorridorKey v2 inference, with the despill / respill models of this fork "
                    "(see README: --arch, --size, --fit, --hint, --respill)")
    ap.add_argument("--input", required=True,
                    help="Input video file or directory of image frames.")
    ap.add_argument("--output_dir", required=True)
    # corridorkey_respill: model choice
    ap.add_argument("--model", default=None,
                    help="A models.json entry by id (e.g. ck2-2048, gf-1024, stock). Default: --arch ck2 "
                         "--size auto.")
    ap.add_argument("--arch", choices=("ck2", "gf"), default=None,
                    help="ck2 = CorridorKey 2 (default), gf = GreenFormer (CorridorKey 1).")
    ap.add_argument("--size", type=lambda v: v if v == "auto" else int(v), default=None,
                    help="The model's trained size: 1024, 2048 or auto (default): 2048 if the input's longer "
                         "side is over 1024 pixels, else 1024.")
    ap.add_argument("--fit", choices=("square", "native"), default=None,
                    help="square: resize the frame to the model's size x size and back (how the models were "
                         "trained; GreenFormer's only mode). native: the frame at its own size (upstream).")
    ap.add_argument("--weights", default=None,
                    help="A weights file instead of --model / --arch / --size: upstream's runtime "
                         ".safetensors or one made by tools/convert_checkpoint.py.")
    # corridorkey_respill: hints
    ap.add_argument("--hint", choices=respill_options.HINT_MODES, default=None,
                    help="none | key (automatic HSV key, needs --screen) | first-frame (--hint_first_frame) | "
                         "video (--hint_video). Default: none for CK2, key for GreenFormer.")
    ap.add_argument("--screen", default=None,
                    help="For --hint key: green | blue | auto (default) | #rrggbb (the screen's colour).")
    ap.add_argument("--hint_invert", action="store_true", help="Invert your matte (white must be the subject).")
    ap.add_argument("--hint_grow", type=float, default=0.0,
                    help="Grow (> 0) or shrink (< 0) your matte by this many pixels.")
    ap.add_argument("--hint_blur", type=float, default=0.0, help="Blur your matte (Gaussian sigma in pixels).")
    ap.add_argument("--hint_first_frame", default=None,
                    help="Optional matte image/dir; first frame only.")
    ap.add_argument("--hint_video", default=None,
                    help="Optional full-frame hint video or frame directory.")
    ap.add_argument("--hint_quality", type=float, default=None,
                    help="CK2: trust in the hint, 0-1. Default per mode (fork's models: key 0.5, video 0.75, "
                         "first frame 0.95; stock: 0.95). With a hint video and a first-frame matte, frame 1 "
                         "keeps the first-frame default; a value given here sets both.")
    ap.add_argument("--carry_hint_quality", type=float, default=None,
                    help="Trust in the carried (predicted) hints. Default 0.95.")
    ap.add_argument("--no_carry_hint", action="store_true")
    ap.add_argument("--carry_hint", action="store_true",
                    help="Carry predicted hints between windows also with --hint key (off by default there).")
    # corridorkey_respill: respill
    ap.add_argument("--respill", nargs="+", default=None,
                    help="One or more colours from the same pass: auto (default) | black | grey | "
                         "'#rrggbb[@strength]' | r,g,b | hsk:hue,sat,strength.")
    ap.add_argument("--save_parts", action="store_true",
                    help="Also write N and G (and alpha) as scene-linear EXR, for recolor.py.")
    ap.add_argument("--hann_chunk", type=int, default=None,
                    help="Frames per stage-1 window. Default: chosen "
                         "automatically from free GPU memory.")
    ap.add_argument("--hann_stride", type=int, default=None,
                    help="Frames between stage-1 windows. Default: half of "
                         "--hann_chunk.")
    ap.add_argument("--native_resolution", action="store_true", default=True,
                    help="Accepted for clarity; native resolution is always used.")
    ap.add_argument("--low_vram", action="store_true",
                    help="Staged low-memory inference. Passing this or "
                         "--hann_chunk turns off automatic selection.")
    ap.add_argument("--temp_dir",
                    default=str(Path(tempfile.gettempdir()) / "corridorkey_v2"))
    ap.add_argument("--outputs", nargs="*", default=None,
                    help=("Any of: alpha fg/raw_fg checker cutout hint. "
                          "Default: alpha fg."))
    ap.add_argument("--num_frames", type=int, default=-1)
    ap.add_argument("--start_mode", choices=("begin", "middle", "random_middle"),
                    default="begin")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model_scale", type=float, default=1.0,
                    help="Lanczos scale before model inference; 1.0 is native.")
    ap.add_argument("--frame_dir_fps", type=float, default=24.0)
    ap.add_argument("--frame_dir_linear", action="store_true",
                    help="Treat frame-directory inputs as scene-linear RGB.")
    ap.add_argument("--cutout_linear", action="store_true",
                    help="Export cutout as straight linear RGB instead of straight sRGB.")
    ap.add_argument("--despill_strength", type=float, default=None,
                    help="Upstream's extra despill on cutout / checker, 0.0-1.0. Default: 0.5 for the stock "
                         "weights, 0 (fixed) for the fork's models, which are despilled already.")
    ap.add_argument("--linear_brightness", type=float, default=1.0)
    ap.add_argument("--linear_contrast", type=float, default=1.0)
    ap.add_argument("--linear_contrast_pivot", type=float, default=0.18)
    ap.add_argument("--output_format", choices=("video", "exr"),
                    default="video",
                    help=("video: ffmpeg-encoded preview videos (display-"
                          "referred, clipped to [0,1]). exr: unclamped scene-"
                          "linear OpenEXR image sequences (full HDR float)."))
    ap.add_argument("--exr_dtype", choices=("half", "float"), default="half",
                    help="EXR pixel type for --output_format exr. Default: half.")
    ap.add_argument("--ffmpeg_bin", default="ffmpeg")
    ap.add_argument("--ffmpeg_codec", default="libx264")
    ap.add_argument("--crf", type=int, default=12)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--pix_fmt", default="yuv444p10le",
                    help="Pixel format for x264 preview outputs. Default is "
                         "10-bit; pass yuv444p for 8-bit compatibility.")
    ap.add_argument("--bitrate", default=None)
    ap.add_argument("--ffmpeg_threads", type=int, default=2)
    ap.add_argument("--stage2_batch", type=int, default=1,
                    help="Number of /1 output frames to run/render per stage-2 batch.")
    ap.add_argument("--low_vram_foundation_chunk", type=int, default=4)
    ap.add_argument("--low_vram_mlp_chunk_tokens", type=int, default=65536)
    ap.add_argument("--low_vram_enc_frame_chunk", type=int, default=1)
    ap.add_argument("--low_vram_swin_window_batch", type=int, default=16)
    ap.add_argument("--low_vram_full_attn_query_chunk_tokens", type=int,
                    default=2048)
    ap.add_argument("--nondeterministic", action="store_true",
                    help="Use cuDNN's default (faster to pick, not repeatable) algorithms, as upstream does: results "
                         "then vary slightly between runs. Default: deterministic, every run repeats exactly.")
    ap.add_argument("--low_vram_refiner_stripe_pixels", type=int, default=262144,
                    help="Low-VRAM mode: pixels per stripe of the CK2 refiner (0 = whole frames).")
    return ap


def main():
    progress.line_by_line()  # corridorkey_respill: messages show as they happen, also through the launcher
    ap = build_parser()
    args = ap.parse_args()
    try:  # corridorkey_respill: every combination is checked before anything loads
        respill_options.check_paths(args)
        plan = respill_options.resolve(args)
    except (ValueError, WeightsError) as e:
        ap.error(str(e))
    print(f"Model: {plan.entry.label()} - {plan.entry.description or plan.entry.file}")
    print(f"  fit {plan.fit}, hint {plan.hint_mode}"
          + (f" (quality {plan.hint_quality:g}"
             + (f", frame 1 {plan.first_frame_quality:g}" if plan.first_frame_quality is not None else "")
             + f", carry {'on' if plan.carry else 'off'})"
             if plan.arch == "ck2" and plan.hint_mode != "none" else "")
          + (f", matte edits: {plan.edit.describe()}" if plan.edit else ""))
    for note in plan.notes:
        print(f"  {note}")

    if not torch.cuda.is_available():
        raise RuntimeError("CorridorKey v2 runtime requires a CUDA GPU.")
    args.ffmpeg_bin = find_ffmpeg(args.ffmpeg_bin)  # corridorkey_respill: also a venv-only ffmpeg
    if args.output_format == "video":  # corridorkey_respill: EXR output needs no ffmpeg
        require_ffmpeg(args.ffmpeg_bin)
        print(f"  ffmpeg: {args.ffmpeg_bin}")
    try:  # corridorkey_respill: a missing or mismatched weights file is a message, not a traceback
        respill_registry.verify(plan.entry)
    except WeightsError as e:
        sys.exit(f"error: {e}")
    package_root = Path(__file__).resolve().parent
    paths = RuntimePaths.from_package(package_root, str(plan.entry.file))
    writer_cfg = WriterConfig(
        ffmpeg_bin=args.ffmpeg_bin,
        codec=args.ffmpeg_codec,
        crf=args.crf,
        preset=args.preset,
        pix_fmt=args.pix_fmt,
        bitrate=args.bitrate,
        threads=args.ffmpeg_threads,
    )
    # With no explicit memory settings, pick them per clip from free GPU memory.
    auto_vram = args.hann_chunk is None and args.hann_stride is None and not args.low_vram
    hann_chunk = args.hann_chunk if args.hann_chunk is not None else 80
    hann_stride = args.hann_stride if args.hann_stride is not None else max(1, hann_chunk // 2)
    infer_cfg = InferenceConfig(
        hann_chunk=hann_chunk,
        hann_stride=hann_stride,
        auto_vram=auto_vram,
        carry_hint=plan.carry,
        hint_quality=plan.hint_quality if plan.hint_quality is not None else 0.95,
        first_frame_hint_quality=plan.first_frame_quality,
        carry_hint_quality=plan.carry_quality,
        model_scale=args.model_scale,
        num_frames=args.num_frames,
        start_mode=args.start_mode,
        seed=args.seed,
        low_vram=args.low_vram,
        low_vram_foundation_chunk=args.low_vram_foundation_chunk,
        low_vram_mlp_chunk_tokens=args.low_vram_mlp_chunk_tokens,
        low_vram_enc_frame_chunk=args.low_vram_enc_frame_chunk,
        low_vram_swin_window_batch=args.low_vram_swin_window_batch,
        low_vram_full_attn_query_chunk_tokens=(
            args.low_vram_full_attn_query_chunk_tokens),
        low_vram_refiner_stripe_pixels=args.low_vram_refiner_stripe_pixels,
        deterministic=not args.nondeterministic,
        stage2_batch=args.stage2_batch,
        outputs=plan.outputs,
        temp_dir=Path(args.temp_dir),
        linear_brightness=args.linear_brightness,
        linear_contrast=args.linear_contrast,
        linear_contrast_pivot=args.linear_contrast_pivot,
        frame_dir_fps=args.frame_dir_fps,
        frame_dir_linear=args.frame_dir_linear,
        cutout_linear=args.cutout_linear,
        despill_strength=plan.despill_strength,
        output_format=args.output_format,
        exr_dtype=args.exr_dtype,
        fit=plan.fit,
        fit_size=plan.fit_size,
        respill=plan.respill,
        save_parts=plan.save_parts,
        hint_key=plan.key,
        hint_edit=plan.edit,
        stage2_extra_gb_per_mp=respill_options.stage2_extra_gb_per_mp(plan),
        settings_extra=plan.settings(),
    )
    progress.phase("Loading the model...")  # corridorkey_respill
    if plan.arch == "gf":  # corridorkey_respill: GreenFormer runs frame by frame at its own size
        from corridorkey_respill.gf_runtime import run_gf
        from corridorkey_respill.greenformer import load_greenformer
        model = load_greenformer(plan.entry.file, device="cuda")
        run_gf(model, args.input, args.output_dir, infer_cfg, writer_cfg, size=plan.fit_size,
               hint_video_path=args.hint_video)
        return
    model = load_model(paths, device="cuda")
    run_inference(
        model,
        args.input,
        args.output_dir,
        infer_cfg,
        writer_cfg,
        initial_hint_path=args.hint_first_frame,
        hint_video_path=args.hint_video,
    )


if __name__ == "__main__":
    main()
