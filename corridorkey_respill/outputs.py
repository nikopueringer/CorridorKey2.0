"""The fork's extra outputs, written with upstream's own renderers and writers.

For a respill model the stage-2 logits have 10 channels (alpha, A, N, G; corridorkey_respill.ck2). Per frame:
  * upstream's outputs (alpha; fg / cutout / checker from A) when 'auto' is among the --respill colours;
  * for every other colour m, fg / cutout / checker from FG(m) = N + m (G - N), named <output>_<tag>
    (e.g. <clip>_fg_black, <clip>_cutout_ff8800);
  * --outputs hint: the explicit hint the network got (before any carried hint), at the source size;
  * --save_parts: N, G and alpha as scene-linear EXR (<clip>_parts_N_exr, ...) for recolor.py.
FG(m) is computed in fp32 linear light and handed to the renderer asinh-encoded (exactly invertible), so every
output format, the brightness / contrast inverse and the square-fit resize treat it like upstream's own FG.
"""
from __future__ import annotations

import torch

from . import encoding as enc
from .light import apply_light

COLOUR_OUTPUTS = ("fg", "cutout", "checker")


def wants_auto(cfg) -> bool:
    return not cfg.respill or any(r.auto for r in cfg.respill)


def base_outputs(cfg) -> set:
    """What upstream's renderer writes itself: alpha, plus fg / cutout / checker of A when 'auto' is asked for."""
    out = set(cfg.outputs) - {"hint"}
    if not wants_auto(cfg):
        out -= set(COLOUR_OUTPUTS)
    return out


def writer_plan(cfg, suffix: dict) -> list[tuple[str, str, str, bool]]:
    """[(writer name, file suffix, kind, always EXR)]; kind = the upstream output it is written like."""
    plan = [(name, suffix[name], name, False) for name in sorted(base_outputs(cfg))]
    colours = sorted(set(cfg.outputs) & set(COLOUR_OUTPUTS))
    for r in cfg.respill:
        if not r.auto:
            plan += [(f"{name}_{r.tag}", f"{suffix[name]}_{r.tag}", name, False) for name in colours]
    if "hint" in cfg.outputs:
        plan.append(("hint", "hint", "alpha", False))
    if cfg.save_parts:
        plan += [("parts_N", "parts_N", "fg", True), ("parts_G", "parts_G", "fg", True),
                 ("parts_alpha", "parts_alpha", "alpha", True)]
    return plan


def release_all(writers: dict) -> None:
    """Release every writer even when one fails (ffmpeg exiting with an error, a full disk), so none is left open;
    then raise the first error."""
    first = None
    for w in writers.values():
        try:
            w.release()
        except BaseException as e:  # noqa: BLE001 - re-raised below, after the others are released
            if first is None:
                first = e
    if first is not None:
        raise first


def open_writers(writers: dict, cfg, suffix: dict, output_dir: str, clip_name: str, fps: float, size_wh,
                 writer_cfg) -> dict:
    """Create every writer of writer_plan into `writers` (filled one by one, so the caller's cleanup releases
    whatever was opened if a later one fails). Upstream's file names for its own outputs."""
    import os
    from corridorkey.video_io import ExrSequenceWriter, ThreadedVideoWriter
    use_exr = cfg.output_format == "exr"
    for name, sfx, kind, force_exr in writer_plan(cfg, suffix):
        if use_exr or force_exr:
            channels = 4 if kind == "cutout" else (1 if kind == "alpha" else 3)
            writers[name] = ExrSequenceWriter(os.path.join(output_dir, f"{clip_name}_{sfx}_exr"), fps, size_wh,
                                              channels=channels, dtype=cfg.exr_dtype, frame_name=sfx)
        else:
            ext = ".mov" if kind == "cutout" else ".mp4"
            channels = 4 if kind == "cutout" else 3
            trc = "linear" if (kind == "cutout" and cfg.cutout_linear) else "iec61966-2-1"
            writers[name] = ThreadedVideoWriter(os.path.join(output_dir, f"{clip_name}_{sfx}{ext}"), fps, size_wh,
                                                writer_cfg, channels=channels, color_trc=trc)
    return writers


def output_suffixes(despill_strength: float) -> dict:
    """Upstream's file-name suffixes (runtime.run_inference)."""
    return {"alpha": "alpha", "fg": "fg", "checker": f"checker_comp_despill{int(despill_strength * 100):03d}",
            "cutout": "cutout"}


def render_extras(meta: dict, cfg, checker: torch.Tensor, logits: torch.Tensor, render_fn, render_exr_fn) -> dict:
    """logits (N, 10, H, W) -> {writer name: frames} for the respill colours and the parts."""
    others = [r for r in cfg.respill if not r.auto]
    if not others and not cfg.save_parts:
        return {}
    if logits.shape[1] < 10:
        raise RuntimeError("respill outputs need a respill model (10-channel stage-2 output)")
    alpha = logits[:, 0:1].float()
    n_lin = enc.ck2_colour_to_linear(logits[:, 4:7])
    g_lin = enc.ck2_colour_to_linear(logits[:, 7:10])
    colours = set(cfg.outputs) & set(COLOUR_OUTPUTS)
    out = {}
    for r in others:
        if not colours:
            break
        fake = torch.cat([alpha, enc.linear_to_asinh(apply_light(n_lin, g_lin, r.m))], 1)
        for name, frames in render_fn(meta, colours, checker, fake).items():
            out[f"{name}_{r.tag}"] = frames
    if cfg.save_parts:
        for name, x in (("parts_N", n_lin), ("parts_G", g_lin)):
            out[name] = render_exr_fn(meta, {"fg"}, checker, torch.cat([alpha, enc.linear_to_asinh(x)], 1))["fg"]
        out["parts_alpha"] = render_exr_fn(meta, {"alpha"}, checker, logits[:, 0:4].float())["alpha"]
    return out
