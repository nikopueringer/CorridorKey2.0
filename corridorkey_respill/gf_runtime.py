"""GreenFormer inference: frame by frame, always at the model's own square size.

Per frame: decode to linear (as upstream), resize to S x S in linear light, encode for GreenFormer (2.2 gamma,
ImageNet-normalised) with the hint as channel 4, run in fp32 (as the trainer validates it), then hand alpha, A, N and
G to upstream's renderers in CK2's layout (colours asinh-encoded linear), which resize back to the source size in
linear light and write every output format. GreenFormer has no temporal window, no hint quality and no carry.
GreenFormer's colours end at 1 (a sigmoid): HDR input is clipped, with a warning.

Precision: exact fp32, TF32 off for matrix multiplies and cuDNN convolutions. With TF32 the result depends on which
kernel cuDNN picks for a tensor's memory layout: the trainer's evaluator (TF32 matmuls) differs from its own exact
fp32 run by up to 27/255 where alpha is near 0 (tests/parity). Exact fp32 matches the trainer bit for bit, given the
same input; a --hint video matte comes through upstream's hint reader, which rounds it to bf16 (up to ~0.5/255).
"""
from __future__ import annotations

import os
import time

import torch

from corridorkey import runtime as RT
from corridorkey.video_io import (make_checker, make_hint_reader, probe_frame_dir_meta, probe_video_meta,
                                  raw_clip_name)

from . import encoding as enc
from .fit import iter_linear_frames, make_square, square_linear
from .outputs import base_outputs, open_writers, output_suffixes, release_all, render_extras
from .progress import phase


def gf_logits(out: dict) -> torch.Tensor:
    """GreenFormer outputs -> (N, 10, H, W) in CK2's layout: alpha, A, N, G (colours asinh-encoded linear)."""
    def code(x):
        return enc.linear_to_asinh(enc.gf_colour_to_linear(x))
    return torch.cat([out["alpha"].float(), code(out["a"]), code(out["n"]), code(out["g"])], 1)


@torch.inference_mode()
def run_gf(model, input_path: str, output_dir: str, cfg, writer_cfg, *, size: int, hint_video_path=None):
    input_path, output_dir = str(input_path), str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = bool(cfg.deterministic)
    if os.path.isdir(input_path):
        meta = probe_frame_dir_meta(input_path, num_frames=cfg.num_frames, shape_quantum=cfg.shape_quantum,
                                    fps=cfg.frame_dir_fps, exr_linear=cfg.frame_dir_linear, model_scale=1.0)
    else:
        meta = probe_video_meta(input_path, num_frames=cfg.num_frames, shape_quantum=cfg.shape_quantum,
                                native_resolution=True, start_mode=cfg.start_mode, seed=cfg.seed, model_scale=1.0,
                                linear_brightness=cfg.linear_brightness, linear_contrast=cfg.linear_contrast,
                                linear_contrast_pivot=cfg.linear_contrast_pivot)
    make_square(meta, size)
    if cfg.hint_key is not None and cfg.hint_key.settings is None:      # --screen auto: decided from the whole clip
        from .fit import sample_frames_22
        cfg.hint_key.prepare(sample_frames_22(input_path, meta))
    meta["cutout_linear"] = cfg.cutout_linear
    meta["despill_strength"] = cfg.despill_strength
    H_out, W_out = meta["output_hw"]
    T_all = int(meta["num_frames"])
    clip = raw_clip_name(input_path)
    fps = float(meta["native_fps"])
    print(f"  GreenFormer at {size}x{size}, outputs resized back to {W_out}x{H_out} in linear light")
    checker = torch.from_numpy(make_checker(H_out, W_out))
    use_exr = cfg.output_format == "exr"
    render = RT._render_predictions_exr_torch if use_exr else RT._render_predictions_torch
    writers = {}
    hint_reader = None
    try:
        open_writers(writers, cfg, output_suffixes(cfg.despill_strength), output_dir, clip, fps, (W_out, H_out),
                     writer_cfg)
        with open(os.path.join(output_dir, f"{clip}_settings.txt"), "w") as sf:
            sf.write("CorridorKey (GreenFormer respill) Inference Settings Log\n")
            sf.write(f"Input: {input_path}\nOutput Directory: {output_dir}\nResolution: {W_out}x{H_out}\n")
            sf.write(f"FPS: {fps}\nOutputs: {', '.join(sorted(cfg.outputs))}\nOutput Format: {cfg.output_format}\n")
            if use_exr:
                sf.write(f"EXR Pixel Type: {cfg.exr_dtype}\n")
            sf.write(f"Cutout Linear: {cfg.cutout_linear}\n")
            sf.write(f"Deterministic: {cfg.deterministic}\n")
            sf.write(f"Hint Video: {hint_video_path}\nFrame Dir Linear: {cfg.frame_dir_linear}\n"
                     f"Num Frames: {cfg.num_frames}\nStart Mode: {cfg.start_mode}\n")
            for key, value in cfg.settings_extra.items():
                sf.write(f"{key}: {value}\n")
        if cfg.hint_key is None:
            hint_reader = make_hint_reader(hint_video_path, meta, cfg.hint_edit)
        dev = next(model.parameters()).device
        base_outs = base_outputs(cfg)
        warned = False
        phase(f"Keying {T_all} frames...")
        t_start = time.time()
        for t, lin in iter_linear_frames(input_path, meta):
            top = float(lin.max())
            if top > 1.0 + 1e-3 and not warned:
                print(f"  [WARNING] the input goes above 1 (frame {t}: up to {top:.3g} scene-linear). GreenFormer "
                      f"cannot output values above 1, so those highlights are clipped; a CK2 model keeps them.")
                warned = True
            sq = square_linear(lin, meta)[None].to(dev)                              # (1, 3, S, S) linear
            if cfg.hint_key is not None:
                hint = cfg.hint_key.from_linear(sq).to(dev)
            else:
                hint = hint_reader.window(t, t + 1).float().to(dev)                    # (1, 1, S, S)
            out = model(torch.cat([enc.linear_to_gf_rgb(sq), hint], 1))
            logits = gf_logits(out)
            rendered = render(meta, base_outs, checker, logits)
            rendered.update(render_extras(meta, cfg, checker, logits, render, RT._render_predictions_exr_torch))
            if "hint" in writers:
                hl = torch.cat([hint.float(), hint.new_zeros(1, 3, *hint.shape[-2:])], 1)
                rendered["hint"] = render(meta, {"alpha"}, checker, hl)["alpha"]
            for name, frames in rendered.items():
                writers[name].write_many(frames)
            if t == 0 or (t + 1) % 25 == 0 or t + 1 == T_all:
                el = time.time() - t_start
                print(f"      frame {t + 1}/{T_all} ({el / (t + 1):.2f} s/frame)", flush=True)
        phase("Finishing the output files...")
    finally:
        try:
            if hint_reader is not None:
                hint_reader.close()
        finally:
            release_all(writers)
    phase(f"Done: wrote {len(writers)} output{'' if len(writers) == 1 else 's'} for {clip} "
          f"({T_all} frames @ {W_out}x{H_out})")
