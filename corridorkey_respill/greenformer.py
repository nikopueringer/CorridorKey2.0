"""GreenFormer (the CorridorKey 1 network) with the analytic respill head, inference only.

Hiera encoder (timm, built WITHOUT pretrained weights: every tensor comes from the converted checkpoint), two
SegFormer-style decoders (alpha; N / G / A with a FiLM layer), the full-resolution CNN refiner. Tensor names follow
the trainer's src/model_respill_analytic.py GreenFormerRespillAnalytic (analytic2), so weights load strictly.

The network always ran at the 'auto' light condition (the light is applied afterwards by formula), so the condition
layers (patch-embedding bias, FiLM, refiner-stem bias) are evaluated at auto here.

Input  (B, 4, S, S): RGB in a 2.2 gamma, ImageNet-normalised (encoding.linear_to_gf_rgb), plus the alpha hint.
Output alpha, and N, G, A (the colours in the 2.2 gamma), all in [0, 1], at S x S.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import weights as W
from .refiner import AUTO_COND, CNNRefiner, CondConv2d


class MLP(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        return self.proj(x)


class DecoderHead(nn.Module):
    def __init__(self, feature_channels, embedding_dim=256, output_dim=1, film=False):
        super().__init__()
        self.linear_c4 = MLP(feature_channels[3], embedding_dim)
        self.linear_c3 = MLP(feature_channels[2], embedding_dim)
        self.linear_c2 = MLP(feature_channels[1], embedding_dim)
        self.linear_c1 = MLP(feature_channels[0], embedding_dim)
        self.linear_fuse = nn.Conv2d(embedding_dim * 4, embedding_dim, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(embedding_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Conv2d(embedding_dim, output_dim, kernel_size=1)
        self.film = nn.Linear(4, 2 * embedding_dim) if film else None

    def forward(self, features):
        c1, c2, c3, c4 = features
        n = c4.shape[0]
        size = c1.shape[2:]

        def proj(lin, c):
            return lin(c.flatten(2).transpose(1, 2)).transpose(1, 2).view(n, -1, c.shape[2], c.shape[3])
        _c4 = F.interpolate(proj(self.linear_c4, c4), size=size, mode="bilinear", align_corners=False)
        _c3 = F.interpolate(proj(self.linear_c3, c3), size=size, mode="bilinear", align_corners=False)
        _c2 = F.interpolate(proj(self.linear_c2, c2), size=size, mode="bilinear", align_corners=False)
        _c1 = proj(self.linear_c1, c1)
        _c = self.relu(self.bn(self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))))
        if self.film is not None:
            cond = torch.tensor(AUTO_COND, device=_c.device, dtype=_c.dtype)[None]
            gamma, beta = self.film(cond).chunk(2, dim=1)
            _c = _c * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return self.classifier(self.dropout(_c))


class GreenFormerRespill(nn.Module):
    def __init__(self, encoder_name: str, img_size: int, extra_dilations=()):
        super().__init__()
        import timm
        self.img_size = int(img_size)
        self.encoder = timm.create_model(encoder_name, pretrained=False, features_only=True, img_size=self.img_size)
        pe = self.encoder.model.patch_embed
        old = pe.proj
        pe.proj = CondConv2d(4, old.out_channels, old.kernel_size, stride=old.stride, padding=old.padding)
        ch = self.encoder.feature_info.channels()
        self.alpha_decoder = DecoderHead(ch, 256, output_dim=1)
        self.fg_decoder = DecoderHead(ch, 256, output_dim=9, film=True)
        self.refiner = CNNRefiner(13, 64, 10, extra_dilations, cond_stem=True)

    def forward(self, x: torch.Tensor) -> dict:
        B, _, H, Wd = x.shape
        features = self.encoder(x)
        alpha_up = F.interpolate(self.alpha_decoder(features), size=(H, Wd), mode="bilinear", align_corners=False)
        head_up = F.interpolate(self.fg_decoder(features), size=(H, Wd), mode="bilinear", align_corners=False)
        coarse = torch.cat([torch.sigmoid(alpha_up), torch.sigmoid(head_up)], dim=1)
        delta = self.refiner(torch.cat([x[:, :3], coarse], dim=1))
        heads = torch.sigmoid(head_up + delta[:, 1:10])
        return {"alpha": torch.sigmoid(alpha_up + delta[:, 0:1]),
                "n": heads[:, 0:3], "g": heads[:, 3:6], "a": heads[:, 6:9]}


def load_greenformer(path, device: str = "cuda") -> GreenFormerRespill:
    d = W.describe(path)
    if d["kind"] != "respill" or d["arch"] != "gf":
        raise W.WeightsError(f"{path}: not a GreenFormer respill weights file")
    cfg = d["gf_config"]
    print(f"  weights: {path}")
    model = GreenFormerRespill(cfg["encoder"], cfg["img_size"], cfg.get("extra_dilations") or ())
    sd = W.load_tensors(path)
    W.check_keys(model.state_dict().keys(), sd.keys(), str(path))
    model.load_state_dict(sd, strict=True)
    print(f"  loaded {len(sd)} tensors (no pretrained encoder weights downloaded)")
    return model.to(device).eval()
