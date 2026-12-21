"""CK2 respill models on upstream's network: loading and the N / G heads.

The model is upstream's CorridorKeyV3 (its own alpha + despill heads, unchanged) plus, parallel to them on the same
features, heads that predict N and G (6 channels) at the three depatchify sites (final; stage 1's aux and bottleneck
heads only matter in training) and optionally the full-resolution refiner. Upstream's runtime calls model.stage2
directly, never model.forward, so the heads live on stage 2: a forward pre-hook on stage2.depatchify keeps its input
tokens, and a forward hook on stage2 returns the logits widened from 4 to 10 channels:

    0       alpha (raw)          1:4     A, the despilled foreground (after the refiner's correction, if it has one)
    4:7     N                    7:10    G           (colours asinh-encoded linear, straight)

Upstream's renderers read channels 0 and 1:4 only, so its own outputs work unchanged; the respill outputs read 4:10.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import weights as W
from .refiner import FullResRefiner, refine_fullres

PREFIX = "respill_heads."
SITES = {"final": ("stage2", "depatchify"),
         "aux": ("stage1", "aux_depatchify"),
         "bottleneck": ("stage1", "bottleneck_depatchify")}
N_LOGITS = 10


class RespillHeads(nn.Module):
    def __init__(self, model: nn.Module, refiner: dict | None = None):
        super().__init__()
        from corridorkey.blocks import Depatchify
        self.heads = nn.ModuleDict()
        for site, (stage, name) in SITES.items():
            base = getattr(getattr(model, stage), name, None)
            if base is None:
                raise W.WeightsError(f"the model has no {site} depatchify site")
            if base.fourier is not None or base.deconv is None:
                raise W.WeightsError(f"{site}: only overlapping (transposed-conv) depatchify heads are supported")
            self.heads[site] = Depatchify(base.in_dim, out_channels=6, r=base.r, zero_init_all=True,
                                          overlap_mult=base.overlap_mult)
        self.refiner = None
        if refiner:
            if refiner.get("kind") != "fullres":
                raise W.WeightsError(f"refiner {refiner}: only the full-resolution refiner is supported")
            self.refiner = FullResRefiner(hidden=int(refiner["hidden"]), despill=bool(refiner["despill"]),
                                          extra_dilations=refiner.get("extra_dilations") or ())
        self._feat = None
        self.capture = False      # tests: keep the last widened logits in .last
        self.last = None


def attach(model: nn.Module, heads: RespillHeads) -> None:
    """Hang the heads on stage 2 (they move with it between CPU and GPU) and hook them into its forward."""
    s2 = model.stage2
    s2.respill_heads = heads

    def keep_tokens(_m, args):
        heads._feat = args[0]
    s2.depatchify.register_forward_pre_hook(keep_tokens)

    def widen(_m, args, output):
        if isinstance(output, tuple):
            raise RuntimeError("stage 2 with the /4 refine head (refine4) is not supported by the respill heads")
        rgb, logits, feat = args[0], output, heads._feat
        heads._feat = None
        B, T, _, H, W_ = logits.shape
        flat = lambda t, c: t.reshape(B * T, c, H, W_)  # noqa: E731
        ng = heads.heads["final"](feat)                                   # (BT, 6, H, W)
        n, g, a = ng[:, 0:3], ng[:, 3:6], flat(logits[:, :, 1:4], 3)
        if heads.refiner is not None:
            n, g, a2 = refine_fullres(heads.refiner, flat(rgb, 3), flat(logits[:, :, 0:1], 1), a, n, g)
            if a2 is not None:
                a = a2
        out = torch.cat([logits[:, :, 0:1], a.reshape(B, T, 3, H, W_).to(logits.dtype),
                         n.reshape(B, T, 3, H, W_).to(logits.dtype), g.reshape(B, T, 3, H, W_).to(logits.dtype)],
                        dim=2)
        if heads.capture:
            heads.last = out
        return out
    s2.register_forward_hook(widen)


def load_respill_ck2(paths, device: str = "cuda"):
    """A CK2 respill weights file -> CorridorKeyV3 with the heads attached (strict on every tensor)."""
    from corridorkey.model import CorridorKeyV3
    d = W.describe(paths.weights)
    if d["kind"] != "respill" or d["arch"] != "ck2":
        raise W.WeightsError(f"{paths.weights}: not a CK2 respill weights file")
    sd = W.load_tensors(paths.weights)
    cfg = dict(d["model_config"])
    cfg["cradio_repo"] = str(paths.cradio_dir)
    cfg["moge_checkpoint"] = str(paths.moge_checkpoint)
    cfg["rvm_ckpt"] = str(paths.rvm_ckpt)
    cfg["foundation_stats_path"] = str(paths.foundation_stats)
    cfg["gradient_checkpoint"] = False
    cfg["device"] = device
    cfg["stage1_recurrent_64_sites"] = ()
    print(f"  weights: {paths.weights}")
    model = CorridorKeyV3(**cfg)
    base = {k: v for k, v in sd.items() if not k.startswith(PREFIX)}
    own = [k for k in model.state_dict() if not k.startswith("foundations.")]
    W.check_keys(own, base, f"{paths.weights} (stage 1 / stage 2)")
    model.load_state_dict(base, strict=False)
    heads = RespillHeads(model, d["refiner"])
    hsd = {k[len(PREFIX):]: v for k, v in sd.items() if k.startswith(PREFIX)}
    W.check_keys(heads.state_dict().keys(), hsd.keys(), f"{paths.weights} (respill heads)")
    heads.load_state_dict(hsd, strict=True)
    heads.to(next(model.stage2.parameters()).device)
    attach(model, heads)
    ref = d["refiner"]
    print(f"  loaded {len(sd)} tensors; N / G heads attached"
          + (f", full-resolution refiner (corrects the despill: {ref['despill']}, extra blocks "
             f"{ref.get('extra_dilations') or []})" if ref else ""))
    model.eval()
    del sd
    return model


def has_respill(model) -> bool:
    return getattr(model.stage2, "respill_heads", None) is not None
