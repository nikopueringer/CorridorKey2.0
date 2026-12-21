"""Every colour conversion of the fork, in one place.

Scene-linear RGB is the hub. Each network has its own encoding on the way in and out:

    CK2          in   signed asinh of linear RGB (upstream's color_utils.linear_to_asinh)
                 out  alpha raw (clamped to [0, 1] when written); A / N / G asinh-encoded linear, straight colour
    GreenFormer  in   linear RGB in a pure 2.2 gamma (NOT the sRGB curve), clipped to [0, 1], ImageNet-normalised,
                      plus the alpha hint as channel 4
                 out  alpha and A / N / G after a sigmoid, i.e. in [0, 1]; the colours in the same 2.2 gamma, straight

Display-coded inputs (video, PNG) are decoded with the IEC sRGB curve, as upstream does, so GreenFormer sees
sRGB -> linear -> 2.2 (the encoding of its training plates, which were linear EXRs).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from corridorkey import color_utils as cu

GF_GAMMA = 2.2
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FG_ASINH_MAX = 2.0     # CK2 colour bound before decoding (linear 6.4e4); sinh overflows fp32 from ~10.7

srgb_to_linear = cu.srgb_to_linear
linear_to_srgb = cu.linear_to_srgb
linear_to_asinh = cu.linear_to_asinh
asinh_to_linear = cu.asinh_to_linear


# ------------------------------------------------------------------------------------------------------------ CK2
def ck2_colour_to_linear(y: torch.Tensor) -> torch.Tensor:
    """CK2 colour output (asinh-encoded) -> linear fp32, bounded as in training (+-FG_ASINH_MAX before decoding)."""
    return asinh_to_linear(y.float().clamp(-FG_ASINH_MAX, FG_ASINH_MAX))


def linear_to_22(lin: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Linear -> 2.2 gamma with a linear toe below eps (CK2's colours can be exactly 0 or negative; x^(1/2.2) has an
    infinite slope at 0). The full-resolution refiner of the CK2 models sees its inputs this way (as in training)."""
    g = 1.0 / GF_GAMMA
    return torch.where(lin > eps, lin.clamp(min=eps).pow(g), lin * eps ** (g - 1.0))


# ---------------------------------------------------------------------------------------------------- GreenFormer
def _imagenet(x: torch.Tensor):
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return mean, std


def linear_to_gf_rgb(lin: torch.Tensor) -> torch.Tensor:
    """(N, 3, H, W) linear -> GreenFormer's RGB input: 2.2 gamma in [0, 1], ImageNet-normalised."""
    mean, std = _imagenet(lin)
    return (gf_display(lin) - mean) / std


def gf_display(lin: torch.Tensor) -> torch.Tensor:
    """Linear -> the 2.2 gamma image in [0, 1] (GreenFormer's input before normalising; the HSV key is made on it)."""
    return lin.float().clamp(min=0.0).pow(1.0 / GF_GAMMA).clamp(0.0, 1.0)


def gf_colour_to_linear(x22: torch.Tensor) -> torch.Tensor:
    """GreenFormer colour output (2.2 gamma, [0, 1]) -> linear fp32."""
    return x22.float().clamp(0.0, 1.0).pow(GF_GAMMA)


def asinh_rgb_to_gf_rgb(rgb_asinh: torch.Tensor) -> torch.Tensor:
    """CK2's network input (asinh linear) -> GreenFormer's input RGB (used by the CK2 full-resolution refiner, which
    is GreenFormer's refiner and was trained on this encoding)."""
    return linear_to_gf_rgb(asinh_to_linear(rgb_asinh.float()))


# ----------------------------------------------------------------------------------------------------- resizing
def resize_linear(x: torch.Tensor, hw) -> torch.Tensor:
    """(N, C, H, W) -> (N, C, h, w), bilinear with antialiasing when shrinking. Use on linear light (or a matte):
    the respill formula is linear, so resizing N and G gives the same FG(m) as resizing FG(m)."""
    h, w = int(hw[0]), int(hw[1])
    if tuple(x.shape[-2:]) == (h, w):
        return x
    return F.interpolate(x.float(), size=(h, w), mode="bilinear", align_corners=False, antialias=True)
