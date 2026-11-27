"""Torch-free VRAM and disk estimates.

The desktop GUI imports this module, so it must never import torch (directly
or through another corridorkey module). runtime.py re-exports every name.
"""
from __future__ import annotations

import math


def ceil_to_multiple(x: int, q: int) -> int:
    return max(q, ((int(x) + q - 1) // q) * q)


def scaled_hw(h: int, w: int, scale: float) -> tuple[int, int]:
    scale = float(scale)
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    return max(1, int(round(h * scale))), max(1, int(round(w * scale)))


# Peak GPU memory in GiB by megapixels of model input, measured at each Hann
# chunk size. Keys are low_vram False/True.
_VRAM_PEAK_GB = {
    False: ((8, 24, 48, 80), (
        (0.98, (6.19, 7.52, 9.77, 12.89)),
        (2.21, (7.50, 11.33, 18.66, 24.89)),
        (3.93, (9.06, 14.78, 23.92, 33.19)),
        (8.36, (13.94, 25.96, 45.15, 70.45)),
    )),
    True: ((1, 2, 4, 8, 24, 48, 80), (
        (0.98, (2.71, 2.78, 2.94, 3.25, 4.54, 6.57, 9.50)),
        (2.21, (2.80, 2.97, 3.35, 4.12, 7.69, 13.20, 20.56)),
        (3.93, (2.92, 3.23, 3.85, 5.09, 10.09, 17.57, 27.75)),
        (8.36, (3.25, 3.92, 5.28, 8.38, 20.78, 39.66, 64.65)),
    )),
}
_VRAM_MARGIN_SCALE = 1.1
_VRAM_MARGIN_GB = 0.3


def _interp(x: float, points) -> float:
    """Piecewise-linear through (x, y) points, extrapolating past the ends."""
    points = list(points)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1 or (x1, y1) == points[-1]:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[0][1]


def estimate_peak_vram_gb(megapixels: float, frames: int, low_vram: bool) -> float:
    """Estimated peak GPU memory for a Hann window of `frames` frames."""
    chunks, rows = _VRAM_PEAK_GB[low_vram]
    frames = max(frames, chunks[0])
    per_chunk = [
        max(_interp(megapixels, [(mp, peaks[i]) for mp, peaks in rows]), rows[0][1][i])
        for i in range(len(chunks))
    ]
    return _interp(frames, zip(chunks, per_chunk))


def select_vram_profile(shape_hw, num_frames: int, budget_gb: float,
                        ceiling_gb: float | None = None):
    """Largest Hann window that fits `budget_gb`, as (chunk, stride, low_vram, estimate).

    Bigger windows give better temporal consistency, and low-VRAM mode is
    exact, so a larger low-VRAM window is preferred over a smaller normal one.
    Profiles estimated at `ceiling_gb` or more are skipped (used after an
    out-of-memory failure). Falls back to a single-frame window when nothing
    is estimated to fit.
    """
    megapixels = shape_hw[0] * shape_hw[1] / 1e6
    estimate = 0.0
    for chunk in reversed(_VRAM_PEAK_GB[True][0]):
        for low_vram in (False, True):
            if chunk not in _VRAM_PEAK_GB[low_vram][0]:
                continue
            estimate = estimate_peak_vram_gb(megapixels, min(chunk, num_frames), low_vram)
            if ceiling_gb is not None and estimate >= ceiling_gb:
                continue
            if estimate * _VRAM_MARGIN_SCALE + _VRAM_MARGIN_GB <= budget_gb:
                return chunk, max(1, chunk // 2), low_vram, estimate
    return 1, 1, True, estimate


def estimate_render_requirements(height: int, width: int, frames: int, *,
                                 model_scale: float = 1.0,
                                 outputs=("alpha", "fg"),
                                 output_format: str = "video",
                                 exr_dtype: str = "half",
                                 low_vram: bool = False,
                                 hann_chunk: int | None = None,
                                 preview_format: str = "match",
                                 fps: float = 24.0,
                                 shape_quantum: int = 128) -> dict:
    """Pure pre-render estimate: peak VRAM, output disk bytes and model size.

    Never touches the GPU or the model. Disk figures are deliberately
    conservative upper-ish bounds: EXR uses ZIP compression (about 0.7 of raw
    for noisy float data), ProRes 4444 about 330 Mbit/s at 1080p25 scaled by
    pixels and fps, H.264 (CRF 12, 10-bit 4:4:4) about 60 Mbit/s at 1080p25.
    """
    scale = float(model_scale)
    if not math.isfinite(scale) or not 0.25 <= scale <= 1.0:
        raise ValueError(f"model_scale must be between 0.25 and 1.0, got {model_scale!r}")
    height, width, frames = int(height), int(width), max(0, int(frames))
    model_h = ceil_to_multiple(scaled_hw(height, width, scale)[0], shape_quantum)
    model_w = ceil_to_multiple(scaled_hw(height, width, scale)[1], shape_quantum)
    chunk = int(hann_chunk) if hann_chunk else (8 if low_vram else 24)
    window = max(1, min(chunk, frames)) if frames else 1
    vram = estimate_peak_vram_gb(model_h * model_w / 1e6, window, bool(low_vram))

    pixels = height * width
    seconds = frames / max(float(fps), 1e-6)
    sample_bytes = 2 if exr_dtype == "half" else 4
    total = 0
    for name in set(outputs):
        fmt = "video" if (name == "checker" and preview_format == "video") else output_format
        if fmt == "exr":
            channels = 4 if name == "cutout" else 1 if name == "alpha" else 3
            total += int(pixels * channels * sample_bytes * frames * 0.7)
        elif fmt == "prores" or name == "cutout":
            total += int(330e6 / 8 * (pixels / (1920 * 1080)) * (fps / 25.0) * seconds)
        else:
            total += int(60e6 / 8 * (pixels / (1920 * 1080)) * (fps / 25.0) * seconds)
    return {"vram_gb": float(vram), "disk_bytes": int(total),
            "model_hw": (int(model_h), int(model_w))}
