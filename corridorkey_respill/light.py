"""Respill colours: parsing --respill values and the formula FG(m) = N + m * (G - N).

m is a light in linear RGB relative to the screen's brightness (the trainer's src/despill_cond.py, cond_version 2):
m = 0 removes the screen's light (N), m = (1, 1, 1) turns it into neutral grey of the screen's brightness (G), and its
strength is its luminance. The slider form (hue, saturation, strength) is light_from_hsk.

Accepted values (all from one network pass):
    auto                 the despilled foreground A (the model's own despill head)
    black                N
    grey | gray          G
    #rrggbb[@k]          hue and saturation of the sRGB colour (decoded to linear first), strength k (default 1);
                         the brightness of the hex colour is ignored, so #000000 is refused (use black). The '#' may
                         be left out (a shell treats an unquoted word that starts with '#' as a comment)
    r,g,b                m itself (linear, channels >= 0)
    hsk:hue,sat,k        hue and saturation from 0 to 1, strength k
"""
from __future__ import annotations

import colorsys
import math
import re
from dataclasses import dataclass

import numpy as np
import torch

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float64)
TRAINED_STRENGTH = (0.2, 2.0)
TRAINED_CHANNEL_MAX = 3.0
_HEX = re.compile(r"^#?([0-9a-f]{6})(?:@([0-9.eE+-]+))?$")


def luminance(m) -> float:
    return float(np.asarray(m, np.float64) @ LUMA)


def light_from_hsk(hue: float, sat: float, strength: float) -> np.ndarray:
    """(hue 0..1, saturation 0..1, strength >= 0) -> m (linear RGB, luminance = strength). Same as the trainer's."""
    u = np.array(colorsys.hsv_to_rgb(hue % 1.0, float(np.clip(sat, 0.0, 1.0)), 1.0), np.float32)
    return (strength * u / max(float(u @ LUMA.astype(np.float32)), 1e-6)).astype(np.float32)


def hsk_from_light(m) -> tuple[float, float, float]:
    """m -> (hue, saturation, strength); the inverse of light_from_hsk (hue 0 for grey or black)."""
    m = np.maximum(np.asarray(m, np.float64), 0.0)
    k = luminance(m)
    if k <= 0.0:
        return 0.0, 0.0, 0.0
    h, s, _ = colorsys.rgb_to_hsv(*(m / max(float(m.max()), 1e-12)))
    return float(h), float(s), k


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _num(x: float) -> str:
    return f"{x:.4g}"


@dataclass(frozen=True)
class Respill:
    spec: str                       # as the user wrote it
    tag: str                        # file-name part: '' for auto (upstream's names), else e.g. 'black', 'ff8800'
    m: tuple | None                 # the light, None = auto (A)

    @property
    def auto(self) -> bool:
        return self.m is None

    def kind(self) -> str:
        if self.m is None:
            return "auto"
        if max(abs(x) for x in self.m) < 1e-9:
            return "black"
        if max(abs(x - 1.0) for x in self.m) < 1e-6:
            return "grey"
        return "colour"

    def describe(self) -> str:
        k = self.kind()
        if k == "auto":
            return "auto (the despilled foreground A)"
        if k == "black":
            return "black (N: the screen's light removed)"
        if k == "grey":
            return "grey (G: the screen's light as neutral grey)"
        h, s, st = hsk_from_light(self.m)
        return (f"{self.spec}: m = ({', '.join(_num(x) for x in self.m)}) = hue {h:.3f}, saturation {s:.3f}, "
                f"strength {st:.3f}")

    def warnings(self) -> list[str]:
        """Lights outside what the models were trained on (strength 0.2-2, channels up to 3)."""
        if self.kind() != "colour":
            return []
        out = []
        k = luminance(self.m)
        top = max(self.m)
        lo, hi = TRAINED_STRENGTH
        if not lo - 1e-4 <= k <= hi + 1e-4:      # (luminance of an hsk light carries float rounding)
            out.append(f"--respill {self.spec}: strength {k:.3g} is outside the trained range {lo}-{hi}")
        if top > TRAINED_CHANNEL_MAX:
            best = k * TRAINED_CHANNEL_MAX / top
            hint = (f"; the strongest trained strength for this hue and saturation is {best:.3g}" if best >= lo
                    else "; this hue and saturation was never trained at any strength in range")
            out.append(f"--respill {self.spec}: channel value {top:.3g} is above the trained maximum "
                       f"{TRAINED_CHANNEL_MAX:g}{hint}")
        return out


def parse_respill(text: str) -> Respill:
    spec = str(text).strip()
    t = spec.lower()
    if t == "auto":
        return Respill(spec, "", None)
    if t == "black":
        return Respill(spec, "black", (0.0, 0.0, 0.0))
    if t in ("grey", "gray"):
        return Respill(spec, "grey", (1.0, 1.0, 1.0))
    hx = _HEX.match(t)
    if hx:
        code, strength = hx.group(1), hx.group(2)
        k = 1.0 if strength is None else float(strength)
        if not math.isfinite(k) or k < 0:
            raise ValueError(f"--respill {spec}: strength must be a number >= 0")
        srgb = [int(code[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [_srgb_to_linear(c) for c in srgb]
        if max(lin) <= 0.0:
            raise ValueError(f"--respill {spec}: a hex colour gives only hue and saturation (its brightness is "
                             f"ignored), so #000000 would be neutral grey at strength 1. For no screen light use "
                             f"--respill black")
        h, s, _ = hsk_from_light(lin)
        m = tuple(float(x) for x in light_from_hsk(h, s, k))
        tag = code + ("" if strength is None else f"_s{_num(k)}")
        return Respill(spec, tag, m)
    if t.startswith("hsk:"):
        parts = t[4:].split(",")
        if len(parts) != 3:
            raise ValueError(f"--respill {spec}: expected hsk:hue,saturation,strength")
        h, s, k = (float(v) for v in parts)
        if not all(math.isfinite(v) for v in (h, s, k)):
            raise ValueError(f"--respill {spec}: hue, saturation and strength must be numbers")
        if not (0.0 <= s <= 1.0) or k < 0:
            raise ValueError(f"--respill {spec}: saturation must be 0-1 and strength >= 0")
        m = tuple(float(x) for x in light_from_hsk(h, s, k))
        return Respill(spec, "hsk" + "_".join(_num(v) for v in (h, s, k)), m)
    if "," in t:
        try:
            v = [float(x) for x in t.split(",")]
        except ValueError:
            v = []
        if len(v) != 3 or not all(math.isfinite(x) for x in v):
            raise ValueError(f"--respill {spec}: expected three numbers r,g,b")
        if min(v) < 0:
            raise ValueError(f"--respill {spec}: light channels must be >= 0")
        return Respill(spec, "rgb" + "_".join(_num(x) for x in v), tuple(v))
    raise ValueError(f"--respill {spec!r}: expected auto, black, grey, #rrggbb[@strength], r,g,b or "
                     f"hsk:hue,saturation,strength")


def parse_respill_list(values) -> list[Respill]:
    out = [parse_respill(v) for v in (values or ["auto"])]
    tags = [r.tag for r in out]
    dup = sorted({t or "auto" for t in tags if tags.count(t) > 1})
    if dup:
        raise ValueError(f"--respill lists the same colour twice: {', '.join(dup)}")
    return out


def apply_light(n_lin: torch.Tensor, g_lin: torch.Tensor, m) -> torch.Tensor:
    """FG(m) = N + m * (G - N), linear light, (N, 3, H, W); fp32, unclamped (values above 1 are kept)."""
    m = torch.as_tensor(m, dtype=torch.float32, device=n_lin.device).view(1, 3, 1, 1)
    n = n_lin.float()
    return n + m * (g_lin.float() - n)
