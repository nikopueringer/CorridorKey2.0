#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
# Must be set before torch initialises its allocator (before any CUDA use).
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path

import torch

from corridorkey.runtime import (
    InferenceConfig,
    RuntimePaths,
    WriterConfig,
    load_model,
    run_inference,
)
from corridorkey.video_io import none_path, require_ffmpeg, validate_hann_window
from corridorkey.outputs import validate_destination
from corridorkey.media_probe import validate_video, count_decoded_video_frames
from corridorkey.device import configure_auto_memory, select_device


def _parse_outputs(values):
    if not values:
        return {"alpha", "fg"}
    out = set()
    aliases = {
        "raw_fg": "fg",
        "foreground": "fg",
    }
    for value in values:
        for part in str(value).split(","):
            part = part.strip().lower()
            if part:
                part = aliases.get(part, part)
                out.add(part)
    allowed = {"alpha", "fg", "checker", "cutout"}
    bad = sorted(out - allowed)
    if bad:
        raise ValueError(f"unsupported --outputs value(s): {bad}")
    return out


def main():
    ap = argparse.ArgumentParser(
        description="CorridorKey v2 native-resolution raw-video inference")
    ap.add_argument("--input", required=True,
                    help="Input video file or directory of image frames.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--weights", default=None,
                    help="Runtime checkpoint (.safetensors or legacy .pt). "
                         "Defaults to weights/corridorkey_v2.safetensors.")
    ap.add_argument("--hint_first_frame", default=None,
                    help="Optional matte image/dir for one reference frame "
                         "(the first processed frame unless --hint_frame is "
                         "given).")
    ap.add_argument("--hint_frame", type=int, default=-1,
                    help="0-based ABSOLUTE source frame the --hint_first_frame "
                         "matte belongs to; it propagates forwards and "
                         "backwards from there. Must lie inside the processed "
                         "range. Default -1: the first processed frame.")
    ap.add_argument("--hint_video", default=None,
                    help="Optional full-frame hint video or frame directory.")
    ap.add_argument("--hint_quality", type=float, default=0.95)
    ap.add_argument("--carry_hint_quality", type=float, default=0.95)
    ap.add_argument("--no_carry_hint", action="store_true")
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
                    help=("Any of: alpha fg/raw_fg checker cutout. "
                          "Default: alpha fg."))
    ap.add_argument("--num_frames", type=int, default=-1)
    ap.add_argument("--start_mode", choices=("begin", "middle", "random_middle"),
                    default="begin")
    ap.add_argument("--start_frame", type=int, default=-1,
                    help="0-based first frame to process. With --num_frames "
                         "processes [start_frame, start_frame + num_frames); "
                         "num_frames <= 0 runs to the end. Works for videos "
                         "and frame folders and overrides --start_mode. A "
                         "--hint_first_frame matte applies to this first frame "
                         "unless --hint_frame says otherwise; "
                         "--hint_video is offset by the same amount. Output "
                         "frames are numbered from 0. Default -1: use --start_mode.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model_scale", type=float, default=1.0,
                    help="Internal resolution: Lanczos scale of the frame before "
                         "model inference (0.25-1.0, 1.0 is native; 0.667 and "
                         "0.5 are typical). Outputs are upsampled back to the "
                         "native size.")
    ap.add_argument("--frame_dir_fps", type=float, default=24.0)
    ap.add_argument("--input_color_space", default="legacy",
                    help="Camera log/gamut profile ID, or legacy (default).")
    from corridorkey.display_mapping import PRESETS
    ap.add_argument("--display_mapping", choices=("legacy", *PRESETS), default="legacy",
                    help="Display transform for working RGB exports and previews.")
    ap.add_argument("--mapping_output", choices=("off", "sdr"), default="sdr",
                    help="sdr maps working RGB video and video checker previews; EXR is never display-mapped. "
                         "Source RGB and camera-log outputs are never tone-mapped.")
    ap.add_argument("--color_output",
                    choices=("processed_working", "processed_source", "source_rgb"),
                    default="processed_working",
                    help="Output RGB policy; source_rgb bypasses RGB processing. EXR uses float precision; video is clipped/quantized and lossy.")
    ap.add_argument("--input_range", choices=("auto", "full", "legal"),
                    default="auto",
                    help="Video signal range override passed to FFmpeg camera decode.")
    ap.add_argument("--frame_dir_linear", action="store_true",
                    help="Treat frame-directory inputs as scene-linear RGB.")
    ap.add_argument("--video_rgb_linear", "--cutout_linear", dest="cutout_linear", action="store_true",
                    help="Export both working Foreground and Cutout video RGB as linear instead of sRGB; alpha stays straight.")
    ap.add_argument("--despill_strength", type=float, default=0.5,
                    help="Despill strength from 0.0 (none) to 1.0 (full). Default: 0.5.")
    ap.add_argument("--despill_color", choices=("auto", "green", "blue"), default="auto",
                    help="Screen colour to despill. auto detects it once per clip "
                         "from the first processed frame. Default: auto.")
    ap.add_argument("--despill_method", choices=("average", "max", "min"), default="average",
                    help="Spill limit: average (default), max (gentle) or min (strong).")
    ap.add_argument("--cutout_premultiplied", action="store_true",
                    help="Premultiply Cutout RGB by alpha (EXR and ProRes 4444; also "
                         "applies to source_rgb colour output). Default: straight.")
    ap.add_argument("--linear_brightness", type=float, default=1.0)
    ap.add_argument("--linear_contrast", type=float, default=1.0)
    ap.add_argument("--linear_contrast_pivot", type=float, default=0.18)
    ap.add_argument("--output_format", choices=("video", "prores", "exr"),
                    default="video",
                    help=("video: configured MP4 codec plus ProRes 4444 cutout. "
                          "prores: ProRes 4444 MOV for all selected outputs. "
                          "Video is clipped to [0,1]. exr: unclamped scene-"
                          "linear OpenEXR image sequences (full HDR float), "
                          "or source-encoded RGB with a source color policy."))
    ap.add_argument("--preview_format", choices=("video", "match"), default="match",
                    help="Checker preview only: video writes MP4 independently of output_format; match retains the main format (CLI default).")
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
    ap.add_argument("--keep_takes", type=int, default=0,
                    help="Keep this many previous renders of the clip as takes (0-50) "
                         "instead of deleting them when re-rendering. Default 0.")
    ap.add_argument("--stage2_batch", type=int, default=1,
                    help="Number of /1 output frames to run/render per stage-2 batch.")
    ap.add_argument("--exr_workers", type=int, default=None,
                    help="Threads per EXR output that compress and write frames "
                         "at once (default min(4, CPU cores)). Each file is "
                         "still written whole by one thread, so output is "
                         "identical for any value.")
    ap.add_argument("--low_vram_foundation_chunk", type=int, default=4)
    ap.add_argument("--low_vram_mlp_chunk_tokens", type=int, default=65536)
    ap.add_argument("--low_vram_enc_frame_chunk", type=int, default=1)
    ap.add_argument("--low_vram_swin_window_batch", type=int, default=16)
    ap.add_argument("--low_vram_full_attn_query_chunk_tokens", type=int,
                    default=2048)
    args = ap.parse_args()
    if not 0 <= args.keep_takes <= 50:
        ap.error("--keep_takes must be between 0 and 50")

    hann_chunk = args.hann_chunk if args.hann_chunk is not None else 80
    hann_stride = args.hann_stride if args.hann_stride is not None else max(1, hann_chunk // 2)
    try:
        validate_hann_window(hann_chunk, hann_stride)
        validate_destination(Path(args.output_dir), args.input)
    except ValueError as exc:
        ap.error(str(exc))

    if args.hint_frame < -1:
        ap.error(f"--hint_frame must be >= 0 (or -1 for the first frame), "
                 f"got {args.hint_frame}")
    if args.hint_frame >= 0:
        if none_path(args.hint_first_frame) is None:
            ap.error("--hint_frame needs --hint_first_frame")
        if args.start_frame >= 0 and args.hint_frame < args.start_frame:
            ap.error(f"--hint_frame {args.hint_frame} is before --start_frame "
                     f"{args.start_frame}")
        if (args.start_frame >= 0 and args.num_frames > 0
                and args.hint_frame >= args.start_frame + args.num_frames):
            ap.error(f"--hint_frame {args.hint_frame} is past the processed "
                     f"range (--start_frame {args.start_frame} + --num_frames "
                     f"{args.num_frames})")
        if args.start_frame < 0 and args.start_mode != "begin":
            ap.error("--hint_frame with --start_mode middle/random_middle "
                     "needs an explicit --start_frame")

    require_ffmpeg(args.ffmpeg_bin)
    if not Path(args.input).is_dir():
        validate_video(args.input)
        if args.input_color_space != "legacy" or args.color_output == "source_rgb":
            # Validate the actual decode before allocating GPU/model memory.
            # run_inference reuses this cached count when calculating ranges.
            count_decoded_video_frames(args.input, args.ffmpeg_bin)
    device = select_device()
    package_root = Path(__file__).resolve().parent
    paths = RuntimePaths.from_package(package_root, args.weights)
    writer_cfg = WriterConfig(
        ffmpeg_bin=args.ffmpeg_bin,
        codec=args.ffmpeg_codec,
        crf=args.crf,
        preset=args.preset,
        pix_fmt=args.pix_fmt,
        bitrate=args.bitrate,
        threads=args.ffmpeg_threads,
        keep_takes=args.keep_takes,
    )
    # With no explicit memory settings, pick them per clip from free GPU memory.
    auto_vram = args.hann_chunk is None and args.hann_stride is None and not args.low_vram
    if auto_vram:
        configure_auto_memory(device)
    infer_cfg = InferenceConfig(
        hann_chunk=hann_chunk,
        hann_stride=hann_stride,
        auto_vram=auto_vram,
        carry_hint=not args.no_carry_hint,
        hint_quality=args.hint_quality,
        carry_hint_quality=args.carry_hint_quality,
        model_scale=args.model_scale,
        num_frames=args.num_frames,
        start_mode=args.start_mode,
        start_frame=args.start_frame,
        hint_frame=args.hint_frame,
        seed=args.seed,
        low_vram=args.low_vram,
        low_vram_foundation_chunk=args.low_vram_foundation_chunk,
        low_vram_mlp_chunk_tokens=args.low_vram_mlp_chunk_tokens,
        low_vram_enc_frame_chunk=args.low_vram_enc_frame_chunk,
        low_vram_swin_window_batch=args.low_vram_swin_window_batch,
        low_vram_full_attn_query_chunk_tokens=(
            args.low_vram_full_attn_query_chunk_tokens),
        stage2_batch=args.stage2_batch,
        exr_workers=args.exr_workers,
        outputs=_parse_outputs(args.outputs),
        temp_dir=Path(args.temp_dir),
        linear_brightness=args.linear_brightness,
        linear_contrast=args.linear_contrast,
        linear_contrast_pivot=args.linear_contrast_pivot,
        frame_dir_fps=args.frame_dir_fps,
        input_color_space=args.input_color_space,
        display_mapping=args.display_mapping,
        mapping_output=args.mapping_output,
        color_output=args.color_output,
        input_range=args.input_range,
        frame_dir_linear=args.frame_dir_linear,
        cutout_linear=args.cutout_linear,
        despill_strength=args.despill_strength,
        despill_color=args.despill_color,
        despill_method=args.despill_method,
        cutout_premultiplied=args.cutout_premultiplied,
        output_format=args.output_format,
        preview_format=args.preview_format,
        exr_dtype=args.exr_dtype,
    )
    try:
        infer_cfg.validate()
    except ValueError as exc:
        ap.error(str(exc))
    model = load_model(paths, device=device)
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
