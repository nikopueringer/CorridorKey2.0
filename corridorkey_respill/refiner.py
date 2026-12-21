"""GreenFormer's full-resolution CNN refiner, used by GreenFormer itself and by the newer CK2 models.

CNNRefiner: 3x3 stem, dilated residual blocks d = 1 / 2 / 4 / 8 with GroupNorm (~65 px window), optional extra blocks
(their dilations kept in the buffer extra_dilations), 1x1 output scaled by 10. Tensor names follow the trainer's
src/model_transformer.py CNNRefinerModule, so weights load strictly.

The refiner only ever saw the 'auto' light condition: GreenFormer's stem is a conv plus a small linear layer of
that condition (CondConv2d), evaluated here at auto, the same function as the trainer's constant condition planes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import encoding as enc

AUTO_COND = (0.0, 0.0, 0.0, 1.0)


class CondConv2d(nn.Conv2d):
    """A conv over the image channels plus a per-output-channel bias from the (auto) light condition."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, cond_dim=4):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.cond = nn.Linear(cond_dim, out_channels)

    def forward(self, x):
        y = self._conv_forward(x, self.weight, self.bias)
        c = torch.tensor(AUTO_COND, device=y.device, dtype=y.dtype)[None]
        return y + self.cond(c)[:, :, None, None]


class RefinerBlock(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, channels)

    def forward(self, x):
        out = self.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.relu(out + x)


class CNNRefiner(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64, out_channels: int = 10, extra_dilations=(),
                 cond_stem: bool = False):
        super().__init__()
        conv = (CondConv2d(in_channels, hidden, 3, padding=1) if cond_stem
                else nn.Conv2d(in_channels, hidden, 3, padding=1))
        self.stem = nn.Sequential(conv, nn.GroupNorm(8, hidden), nn.ReLU(inplace=True))
        self.res1 = RefinerBlock(hidden, 1)
        self.res2 = RefinerBlock(hidden, 2)
        self.res3 = RefinerBlock(hidden, 4)
        self.res4 = RefinerBlock(hidden, 8)
        dil = [int(d) for d in extra_dilations or ()]
        if dil:
            self.extra = nn.ModuleList([RefinerBlock(hidden, d) for d in dil])
            self.register_buffer("extra_dilations", torch.tensor(dil, dtype=torch.int64))
        self.final = nn.Conv2d(hidden, out_channels, 1)

    def forward(self, x):
        x = self.res4(self.res3(self.res2(self.res1(self.stem(x)))))
        for b in getattr(self, "extra", ()):
            x = b(x)
        return self.final(x) * 10.0


def _blocks(net: CNNRefiner):
    return [net.res1, net.res2, net.res3, net.res4, *getattr(net, "extra", ())]


class _Tiler:
    """Runs a CNNRefiner on one frame stripe by stripe, with the same result as the whole frame up to float rounding.

    GroupNorm normalises with statistics over the whole frame, so plain tiling would change the result. Per residual
    block (and the stem) the frame is swept up to three times: (A) the first conv over every stripe, summing its
    GroupNorm statistics; (B) the second conv, given the first's statistics, summing its own; (C) the block's output,
    given both. Each stripe reads its input with a border of twice the dilation, enough for both 3x3 convs to see
    exactly what they see on the whole frame (zero padding only at the frame's own edges). Between blocks the
    full-frame activations wait in pinned CPU memory at fp32, laid out row by row (H, C, W) so a stripe is one
    contiguous copy; the GPU holds one stripe at a time. Numerics follow the whole-frame forward under autocast:
    convs in the autocast dtype, GroupNorm, ReLU and the residual in fp32."""

    def __init__(self, net: CNNRefiner, rows: int, cache: dict):
        self.net, self.rows, self.cache = net, int(rows), cache   # cache: reused pinned CPU buffers by shape

    def stripes(self, H):
        for y0 in range(0, H, self.rows):
            yield y0, min(y0 + self.rows, H)

    @staticmethod
    def read(src, y0, y1, halo, dev):
        """Rows y0-halo .. y1+halo of a (1, C, H, W) GPU tensor or a (H, C, W) CPU buffer, as a (1, C, r, W + 2 halo)
        fp32 GPU tensor, zero outside the frame."""
        frame = src.dim() == 4                       # (1, C, H, W) frame tensor, else an (H, C, W) row buffer
        H = src.shape[-2] if frame else src.shape[0]
        a, b = max(y0 - halo, 0), min(y1 + halo, H)
        t = src[..., a:b, :] if frame else src[a:b].to(dev, non_blocking=True).permute(1, 0, 2)[None]
        return F.pad(t.float(), (halo, halo, a - (y0 - halo), (y1 + halo) - b))

    @staticmethod
    def conv(conv: nn.Conv2d, x):
        """A 3x3 (or 1x1) conv without padding: the caller supplies the border."""
        return F.conv2d(x, conv.weight, conv.bias, conv.stride, 0, conv.dilation, conv.groups)

    @staticmethod
    def stats_add(acc, y, groups):
        g = y.float().reshape(y.shape[0], groups, -1)
        acc[0] += g.sum(-1).double()
        acc[1] += (g * g).sum(-1).double()
        acc[2] += g.shape[-1]

    @staticmethod
    def gn(gn: nn.GroupNorm, y, acc):
        """GroupNorm of y with the frame's statistics acc (sum, sum of squares, count per group), in fp32."""
        mean = acc[0] / acc[2]
        var = (acc[1] / acc[2] - mean * mean).clamp(min=0.0)
        n, c = y.shape[:2]
        g = y.float().reshape(n, gn.num_groups, -1)
        g = (g - mean.float()[..., None]) * torch.rsqrt(var.float()[..., None] + gn.eps)
        return g.reshape(y.shape) * gn.weight.float().view(1, c, 1, 1) + gn.bias.float().view(1, c, 1, 1)

    @staticmethod
    def frame_only(t, y0, y1, halo, H):
        """Zero the part of a (stripe + halo) activation outside the frame (the next conv's zero padding)."""
        top, bottom = max(0, halo - y0), max(0, y1 + halo - H)
        t[..., :top, :] = 0
        if bottom:
            t[..., t.shape[-2] - bottom:, :] = 0
        t[..., :, :halo] = 0
        t[..., :, t.shape[-1] - halo:] = 0
        return t

    def new_acc(self, groups, dev):
        z = torch.zeros(1, groups, dtype=torch.float64, device=dev)
        return [z, z.clone(), 0]

    def run(self, x: torch.Tensor) -> torch.Tensor:
        """x (1, C, H, W) on the GPU -> the refiner's output (1, out, H, W), as CNNRefiner.forward."""
        net, dev = self.net, x.device
        _, _, H, W = x.shape
        conv0, gn0 = net.stem[0], net.stem[1]
        key = (H, conv0.out_channels, W)
        if key not in self.cache:
            self.cache.clear()
            self.cache[key] = [torch.empty(key, dtype=torch.float32, pin_memory=dev.type == "cuda") for _ in range(2)]
        cur, nxt = self.cache[key]

        def store(dst, y0, y1, t):
            dst[y0:y1].copy_(t[0].permute(1, 0, 2))
        acc = self.new_acc(gn0.num_groups, dev)
        for y0, y1 in self.stripes(H):                                                # stem: conv -> GN -> ReLU
            self.stats_add(acc, self.conv(conv0, self.read(x, y0, y1, 1, dev)), gn0.num_groups)
        for y0, y1 in self.stripes(H):
            store(cur, y0, y1, torch.relu(self.gn(gn0, self.conv(conv0, self.read(x, y0, y1, 1, dev)), acc)))
        for blk in _blocks(net):
            d = blk.conv1.dilation[0]
            acc1, acc2 = self.new_acc(blk.gn1.num_groups, dev), self.new_acc(blk.gn2.num_groups, dev)
            for y0, y1 in self.stripes(H):                                            # (A) conv1 statistics
                self.stats_add(acc1, self.conv(blk.conv1, self.read(cur, y0, y1, d, dev)), blk.gn1.num_groups)

            def conv2_out(y0, y1):
                xin = self.read(cur, y0, y1, 2 * d, dev)                              # stripe + 2d
                h1 = torch.relu(self.gn(blk.gn1, self.conv(blk.conv1, xin), acc1))   # stripe + d
                return self.conv(blk.conv2, self.frame_only(h1, y0, y1, d, H)), xin
            for y0, y1 in self.stripes(H):                                            # (B) conv2 statistics
                self.stats_add(acc2, conv2_out(y0, y1)[0], blk.gn2.num_groups)
            for y0, y1 in self.stripes(H):                                            # (C) the block's output
                y2, xin = conv2_out(y0, y1)
                res = xin[..., 2 * d:2 * d + (y1 - y0), 2 * d:2 * d + W]
                store(nxt, y0, y1, torch.relu(self.gn(blk.gn2, y2, acc2) + res))
            cur, nxt = nxt, cur
        return torch.cat([self.conv(net.final, self.read(cur, y0, y1, 0, dev)) * 10.0
                          for y0, y1 in self.stripes(H)], -2)


class FullResRefiner(nn.Module):
    """The CK2 models' refiner (state-dict prefix respill_heads.refiner.): GreenFormer's refiner on CK2's outputs.
    in: GreenFormer-normalised RGB (3) + alpha, N, G, A (10, colours 2.2-encoded in [0, 1]); out: deltas (10) for
    alpha (unused: CK2's matte is kept), N, G, A, added in logit space. despill_flag: also correct A."""

    def __init__(self, hidden: int = 64, despill: bool = False, extra_dilations=()):
        super().__init__()
        self.net = CNNRefiner(13, hidden, 10, extra_dilations)
        self.register_buffer("despill_flag", torch.tensor(1.0 if despill else 0.0))
        self._tile_buffers = {}

    def stripe_rows(self, width: int) -> int:
        return max(32, int(self.tile) // max(int(width), 1))

    @property
    def despill(self) -> bool:
        return bool(float(self.despill_flag) > 0.5)

    tile: int | None = None      # low-VRAM mode: pixels per stripe (same result up to float rounding, see _Tiler)

    def forward(self, x_norm: torch.Tensor, preds: torch.Tensor) -> torch.Tensor:
        # one frame at a time, as in training (a 2048 frame's 64-channel activations are ~1 GiB each)
        out = []
        for i in range(x_norm.shape[0]):
            x = torch.cat([x_norm[i:i + 1], preds[i:i + 1].to(x_norm.dtype)], 1)
            out.append(_Tiler(self.net, self.stripe_rows(x.shape[-1]), self._tile_buffers).run(x) if self.tile
                       else self.net(x))
        return torch.cat(out, 0)


def refine_fullres(refiner: FullResRefiner, rgb: torch.Tensor, alpha: torch.Tensor, fg: torch.Tensor,
                   n: torch.Tensor, g: torch.Tensor):
    """(BT, ...) CK2 tensors at /1 (rgb, fg, n, g asinh-encoded; alpha raw) -> refined (N, G, A or None).
    The correction is added in CK2's own encoding: x' = x + (L(refined) - L(guess)), L = asinh(x^2.2), so a zero
    delta is exactly no change (the trainer's src/ck2/fr_refiner.py refine_fullres)."""
    def to22(t):
        return enc.linear_to_22(enc.ck2_colour_to_linear(t)).clamp(0.0, 1.0)

    if refiner.tile:
        return _refine_fullres_stripes(refiner, rgb, alpha, fg, n, g, to22)
    heads = torch.cat([to22(n), to22(g), to22(fg)], 1)                                   # N, G, A
    preds = torch.cat([alpha.float().clamp(0.0, 1.0), heads], 1)
    d = refiner(enc.asinh_rgb_to_gf_rgb(rgb), preds).float()
    h = heads.clamp(1e-4, 1.0 - 1e-4)
    r = torch.sigmoid(torch.logit(h) + d[:, 1:10])

    def lin_asinh(t):
        return enc.linear_to_asinh(t.pow(enc.GF_GAMMA))
    delta = lin_asinh(r) - lin_asinh(h)
    a = fg + delta[:, 6:9].to(fg.dtype) if refiner.despill else None
    return n + delta[:, 0:3].to(n.dtype), g + delta[:, 3:6].to(g.dtype), a


def _refine_fullres_stripes(refiner, rgb, alpha, fg, n, g, to22):
    """refine_fullres for low-VRAM mode: the same arithmetic, frame by frame and in stripes of rows, so no
    full-frame temporaries beyond the inputs and outputs (the refiner itself runs tiled, see _Tiler)."""
    BT, _, H, W = n.shape
    rows = refiner.stripe_rows(W)
    n_out, g_out = n.clone(), g.clone()
    a_out = fg.clone() if refiner.despill else None

    def lin_asinh(t):
        return enc.linear_to_asinh(t.pow(enc.GF_GAMMA))
    for i in range(BT):
        f = slice(i, i + 1)
        x = torch.empty((1, 13, H, W), device=n.device, dtype=torch.float32)
        for y0 in range(0, H, rows):
            r = slice(y0, min(y0 + rows, H))
            x[:, 0:3, r] = enc.asinh_rgb_to_gf_rgb(rgb[f, :, r])
            x[:, 3:4, r] = alpha[f, :, r].float().clamp(0.0, 1.0)
            x[:, 4:13, r] = torch.cat([to22(n[f, :, r]), to22(g[f, :, r]), to22(fg[f, :, r])], 1)
        d = _Tiler(refiner.net, rows, refiner._tile_buffers).run(x)
        for y0 in range(0, H, rows):
            r = slice(y0, min(y0 + rows, H))
            h = x[:, 4:13, r].clamp(1e-4, 1.0 - 1e-4)
            delta = lin_asinh(torch.sigmoid(torch.logit(h) + d[:, 1:10, r].float())) - lin_asinh(h)
            n_out[f, :, r] = n[f, :, r] + delta[:, 0:3].to(n.dtype)
            g_out[f, :, r] = g[f, :, r] + delta[:, 3:6].to(g.dtype)
            if a_out is not None:
                a_out[f, :, r] = fg[f, :, r] + delta[:, 6:9].to(fg.dtype)
        del x, d
    return n_out, g_out, a_out
