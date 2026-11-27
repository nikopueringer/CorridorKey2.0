"""Screen-colour despill shared by the queue renderer, OFX worker and previews.

All functions operate on straight (unpremultiplied) scene-linear RGB.

Spill is the amount by which the screen channel exceeds a limit built from the
two other channels. The removed energy is redistributed equally to those two
channels, preserving the previous green "average" behaviour exactly.

Methods differ only in the limit:
  average  (other1 + other2) / 2   balanced, the historical default
  max      max(other1, other2)     gentle, keeps more of the original colour
  min      min(other1, other2)     strong, removes more screen tint
"""
from __future__ import annotations

import numpy as np
import torch

COLORS = ("auto", "green", "blue")
METHODS = ("average", "max", "min")
_SCREEN = {"green": 1, "blue": 2}


def validate(color: str, method: str) -> None:
    if color not in COLORS:
        raise ValueError(f"unsupported despill colour {color!r}; choose one of {', '.join(COLORS)}")
    if method not in METHODS:
        raise ValueError(f"unsupported despill method {method!r}; choose one of {', '.join(METHODS)}")


def _others(screen: str) -> tuple[int, int]:
    index = _SCREEN[screen]
    return tuple(i for i in range(3) if i != index)  # type: ignore[return-value]


def despill_torch(rgb: torch.Tensor, strength: float = 0.5, color: str = "green",
                  method: str = "average") -> torch.Tensor:
    """Despill NCHW (or CHW) RGB. ``color`` must already be resolved (green/blue)."""
    if strength <= 0.0:
        return rgb
    if color not in _SCREEN:
        raise ValueError(f"resolve despill colour before rendering, got {color!r}")
    validate(color, method)
    axis = rgb.dim() - 3
    channels = list(torch.unbind(rgb, dim=axis))
    s = _SCREEN[color]
    a, b = _others(color)
    if method == "average":
        limit = (channels[a] + channels[b]) * 0.5
    elif method == "max":
        limit = torch.maximum(channels[a], channels[b])
    else:
        limit = torch.minimum(channels[a], channels[b])
    spill = (channels[s] - limit).clamp(min=0.0)
    full = list(channels)
    full[s] = channels[s] - spill
    full[a] = channels[a] + spill * 0.5
    full[b] = channels[b] + spill * 0.5
    result = torch.stack(full, dim=axis)
    if strength >= 1.0:
        return result
    return rgb * (1.0 - strength) + result * strength


def despill_numpy(rgb: np.ndarray, strength: float = 0.5, color: str = "green",
                  method: str = "average") -> np.ndarray:
    """Despill HWC or NHWC float RGB (channel-last, RGB order)."""
    if strength <= 0.0:
        return rgb
    tensor = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32))
    moved = torch.movedim(tensor, -1, -3)
    return torch.movedim(despill_torch(moved, strength, color, method), -3, -1).numpy()


def detect_screen_color(rgb: np.ndarray | torch.Tensor) -> str:
    """Guess the screen colour from channel-last RGB (any transfer function).

    The screen normally dominates a keying plate, so compare how strongly green
    and blue exceed the other channels across the frame. Ties choose green.
    """
    if isinstance(rgb, torch.Tensor):
        rgb = rgb.detach().float().cpu().numpy()
    data = np.asarray(rgb, dtype=np.float32).reshape(-1, rgb.shape[-1])[:, :3]
    if data.size == 0:
        return "green"
    finite = np.isfinite(data).all(axis=1)
    data = np.clip(data[finite], 0.0, None)
    if data.size == 0:
        return "green"
    r, g, b = data[:, 0], data[:, 1], data[:, 2]
    green = np.clip(g - np.maximum(r, b), 0.0, None).mean()
    blue = np.clip(b - np.maximum(r, g), 0.0, None).mean()
    return "blue" if blue > green else "green"


def resolve_color(color: str, sample_rgb: np.ndarray | torch.Tensor | None) -> str:
    validate(color, "average")
    if color != "auto":
        return color
    return "green" if sample_rgb is None else detect_screen_color(sample_rgb)
