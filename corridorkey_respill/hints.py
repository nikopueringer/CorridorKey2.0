"""Alpha hints: the automatic HSV key, screen detection, and edits of the user's own matte.

Key (--hint key): the trainer's HSV key (src/dataset_synth.py _coarse, scripts/eval_despill_compare.py hsv_key),
made on the network's input image at the network's size, in the 2.2 gamma the datasets keyed in:
    green   OpenCV hue 35-85, saturation >= 40, value >= 40 (the datasets' fixed green window)
    blue    hue 108 +- 25 (108 = the median hue of the synthetic blue screens), saturation / value >= 40
    #hex    the screen colour's hue +- 25, saturation / value >= min(40, half the screen's own)
    auto    green or blue, decided once per clip from frames spread across it (frames with almost no screen colour,
            such as a fade from black, are skipped); stops if the clip is not clearly one or the other
then 1 - (in range), morphological open + close with a 5 px ellipse. 1 = subject.

User mattes (--hint first-frame / video): optional invert, grow (> 0) or shrink (< 0) by a number of pixels, and a
Gaussian blur (sigma in pixels), all at the matte's own resolution, before upstream's resize to the network.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from . import encoding as enc

GREEN_KEY = (35, 85, 40, 40, 5)          # hue lo / hi (OpenCV 0-179), min saturation / value, kernel
BLUE_HUE = 108
KEY_HALF_WIDTH = 25
KSIZE = 5
AUTO_MIN_SHARE = 0.10                     # one frame: share of it that must look like the screen
AUTO_RATIO = 3.0                          # ... and outnumber the other screen colour by this much
AUTO_FRAMES = 7                           # --screen auto: frames sampled across the clip
AUTO_USABLE = 0.02                        # a sampled frame counts if this share of it looks green or blue
AUTO_CLIP_SHARE = 0.05                    # the clip: mean share of the screen colour over the counted frames


def hsv_key(rgb01: np.ndarray, h_lo: int, h_hi: int, s_lo: int, v_lo: int, ksize: int) -> np.ndarray:
    """(H, W, 3) RGB in [0, 1] (2.2 gamma) -> (H, W) float32 matte, 1 = not screen. Hue wraps around 0 / 179."""
    hsv = cv2.cvtColor((np.clip(rgb01, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV)

    def rng(lo, hi):
        return cv2.inRange(hsv, np.array([lo, s_lo, v_lo], np.uint8), np.array([hi, 255, 255], np.uint8))
    key = rng(max(h_lo, 0), min(h_hi, 179))
    if h_lo < 0:
        key |= rng(h_lo + 180, 179)
    if h_hi > 179:
        key |= rng(0, h_hi - 180)
    fg = cv2.bitwise_not(key)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
    return fg.astype(np.float32) / 255.0


def _hex_to_hsv(text: str) -> tuple[int, int, int]:
    code = text.lstrip("#").lower()
    if len(code) != 6 or any(c not in "0123456789abcdef" for c in code):
        raise ValueError(f"--screen {text}: expected green, blue, auto or #rrggbb")
    srgb = np.array([int(code[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)
    lin = enc.srgb_to_linear(srgb)
    g22 = np.clip(lin, 0, 1) ** (1 / enc.GF_GAMMA)       # the encoding the trainer took the screen's HSV in
    px = np.clip(g22 * 255.0 + 0.5, 0, 255).astype(np.uint8).reshape(1, 1, 3)
    h, s, v = (int(x) for x in cv2.cvtColor(px, cv2.COLOR_RGB2HSV)[0, 0])
    return h, s, v


def key_settings(screen: str) -> tuple[int, int, int, int, int]:
    s = screen.strip().lower()
    if s == "green":
        return GREEN_KEY
    if s == "blue":
        return (BLUE_HUE - KEY_HALF_WIDTH, BLUE_HUE + KEY_HALF_WIDTH, 40, 40, KSIZE)
    h0, s0, v0 = _hex_to_hsv(s)
    return (h0 - KEY_HALF_WIDTH, h0 + KEY_HALF_WIDTH, min(40, s0 // 2), min(40, v0 // 2), KSIZE)


def screen_shares(rgb01: np.ndarray) -> tuple[float, float]:
    """(H, W, 3) 2.2-gamma RGB -> (share that looks like a green screen, share that looks like a blue one)."""
    hsv = cv2.cvtColor((np.clip(rgb01, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(np.int32), hsv[..., 1], hsv[..., 2]
    vivid = (s >= 40) & (v >= 40)
    g = float(np.mean(vivid & (h >= GREEN_KEY[0]) & (h <= GREEN_KEY[1])))
    b = float(np.mean(vivid & (h >= BLUE_HUE - KEY_HALF_WIDTH) & (h <= BLUE_HUE + KEY_HALF_WIDTH)))
    return g, b


def detect_screen_clip(frames) -> tuple[str, str]:
    """Several (H, W, 3) 2.2-gamma frames of one clip -> ('green' | 'blue', a one-line summary); raises when the clip is
    not clearly one or the other. Frames with almost no screen colour are skipped; frames clearly of the other colour
    are an error (the clip changes screen colour)."""
    shares = [screen_shares(f) for f in frames]
    usable = [(g, b) for g, b in shares if g + b >= AUTO_USABLE]
    listed = ", ".join(f"{g:.0%}/{b:.0%}" for g, b in shares)
    if not usable:
        raise ValueError(f"--screen auto: none of the {len(frames)} sampled frames shows a green or blue screen "
                         f"(green/blue shares: {listed}); pass --screen green, blue or #rrggbb")
    g = float(np.mean([u[0] for u in usable]))
    b = float(np.mean([u[1] for u in usable]))
    pick = "green" if g >= AUTO_CLIP_SHARE and g >= AUTO_RATIO * b else \
        "blue" if b >= AUTO_CLIP_SHARE and b >= AUTO_RATIO * g else None
    other = {"green": 1, "blue": 0}.get(pick)
    if pick is None or any(u[other] >= AUTO_MIN_SHARE and u[other] >= AUTO_RATIO * u[1 - other] for u in usable):
        raise ValueError(f"--screen auto: cannot tell the screen colour of this clip (green/blue shares of the "
                         f"sampled frames: {listed}); pass --screen green, blue or #rrggbb")
    return pick, (f"{pick} ({len(usable)} of {len(frames)} sampled frames show the screen; on average {g:.0%} green, "
                  f"{b:.0%} blue)")


def detect_screen(rgb01: np.ndarray) -> tuple[str, float, float]:
    """(H, W, 3) 2.2-gamma RGB -> ('green' | 'blue', green share, blue share) from one frame; raises when unclear."""
    g, b = screen_shares(rgb01)
    if g >= AUTO_MIN_SHARE and g >= AUTO_RATIO * b:
        return "green", g, b
    if b >= AUTO_MIN_SHARE and b >= AUTO_RATIO * g:
        return "blue", g, b
    raise ValueError(f"--screen auto: cannot tell the screen colour from the first frame ({g:.0%} of the pixels "
                     f"look green, {b:.0%} blue); pass --screen green, blue or #rrggbb")


class KeyHint:
    """--hint key: the HSV key of the network's own input frames (display views in sRGB, (T, 3, H, W))."""

    def __init__(self, screen: str = "auto"):
        screen = "auto" if screen.strip().lower() == "auto" else screen
        self.screen = screen
        self.settings = None if screen == "auto" else key_settings(screen)
        self.chosen = None if screen == "auto" else screen

    def prepare(self, frames) -> None:
        """--screen auto: decide the screen colour from frames sampled across the clip (2.2-gamma RGB)."""
        if self.settings is None:
            self.chosen, why = detect_screen_clip(frames)
            self.settings = key_settings(self.chosen)
            print(f"  --screen auto: {why}")

    def frame(self, rgb22: np.ndarray) -> np.ndarray:
        if self.settings is None:            # (prepare() was not called: decide from this first frame)
            self.chosen, g, b = detect_screen(rgb22)
            self.settings = key_settings(self.chosen)
            print(f"  --screen auto: {self.chosen} ({g:.0%} of the first frame looks green, {b:.0%} blue)")
        return hsv_key(rgb22, *self.settings)

    def from_display(self, display: torch.Tensor) -> torch.Tensor:
        """(T, 3, H, W) display-coded sRGB in [0, 1] -> (T, 1, H, W) bf16 key."""
        lin = enc.srgb_to_linear(display.float().clamp(0.0, 1.0))
        rgb22 = enc.gf_display(lin).permute(0, 2, 3, 1).numpy()
        return torch.from_numpy(np.stack([self.frame(x) for x in rgb22]))[:, None].to(torch.bfloat16)

    def from_linear(self, lin: torch.Tensor) -> torch.Tensor:
        """(T, 3, H, W) linear -> (T, 1, H, W) float32 key."""
        rgb22 = enc.gf_display(lin).permute(0, 2, 3, 1).cpu().numpy()
        return torch.from_numpy(np.stack([self.frame(x) for x in rgb22]))[:, None]


@dataclass
class MatteEdit:
    """Edits of a user matte at its own resolution: invert, grow (+px) / shrink (-px), blur (sigma px)."""
    invert: bool = False
    grow: float = 0.0
    blur: float = 0.0

    def active(self) -> bool:
        return self.invert or self.grow != 0 or self.blur > 0

    def __call__(self, m: np.ndarray) -> np.ndarray:
        m = np.clip(m.astype(np.float32, copy=False), 0.0, 1.0)
        if self.invert:
            m = 1.0 - m
        r = int(round(abs(self.grow)))
        if r > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            m = cv2.dilate(m, k) if self.grow > 0 else cv2.erode(m, k)
        if self.blur > 0:
            m = cv2.GaussianBlur(m, (0, 0), sigmaX=float(self.blur), borderType=cv2.BORDER_REFLECT_101)
        return np.clip(m, 0.0, 1.0)

    def describe(self) -> str:
        parts = (["invert"] if self.invert else []) + ([f"grow {self.grow:g} px"] if self.grow > 0 else []) + \
            ([f"shrink {-self.grow:g} px"] if self.grow < 0 else []) + ([f"blur {self.blur:g} px"] if self.blur else [])
        return ", ".join(parts) or "none"
