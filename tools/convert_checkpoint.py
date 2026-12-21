#!/usr/bin/env python3
"""Convert a CorridorKeyTrainer checkpoint (.pth) to the fork's weights-only .safetensors.

This is the only file of the fork that opens a .pth, and it does so with torch.load(weights_only=True): plain
tensors and containers only, no pickled code runs. The '_orig_mod.' prefix (torch.compile) is stripped. The run's
run_config.json (next to the checkpoint) supplies the architecture details for the header.

Supported head types (anything else stops with an error):
  CK2          train_ck2.py --fg_head analytic: upstream's alpha + despill heads plus N / G heads at all three sites,
               optionally the full-resolution refiner (respill_heads.refiner.*, with or without extra blocks and
               with or without its despill correction)
  GreenFormer  train_despill_mix.py --fg_head analytic2: FG head of 9 channels (N, G, A), refiner 13 -> 10, optionally
               extra refiner blocks

  python tools/convert_checkpoint.py SRC.pth weights/ck2-2048.safetensors --id ck2-2048 --register --default
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from corridorkey_respill import weights as W  # noqa: E402
from corridorkey_respill.registry import REGISTRY  # noqa: E402


class Refused(SystemExit):
    pass


def _refuse(msg: str):
    raise Refused(f"refused: {msg}")


def _ck2(sd: dict, run: dict, ck: dict) -> tuple[dict, dict]:
    if run.get("fg_target") != "despill_color" or run.get("fg_head") != "analytic":
        _refuse(f"CK2 run with fg_target {run.get('fg_target')!r}, fg_head {run.get('fg_head')!r}; "
                f"this fork runs analytic respill models (fg_target despill_color, fg_head analytic)")
    if any(k.startswith("light_cond.") for k in sd):
        _refuse("the checkpoint has the FiLM light input (light_cond.*), a different head type")
    want = {"final": (1280, 6, 32, 32), "aux": (512, 6, 16, 16), "bottleneck": (1536, 6, 16, 16)}
    for site, shape in want.items():
        k = f"respill_heads.heads.{site}.deconv.weight"
        if k not in sd or tuple(sd[k].shape) != shape:
            _refuse(f"{k}: expected {shape}, got {tuple(sd[k].shape) if k in sd else 'missing'}")
    ref = {k[len("respill_heads.refiner."):]: v for k, v in sd.items() if k.startswith("respill_heads.refiner.")}
    refiner = None
    if ref:
        if "net.stem.0.weight" not in ref:
            _refuse("the checkpoint has the /4 N/G refiner (respill_heads.refiner.in_proj ...), a different head "
                    "type; only the full-resolution refiner is supported")
        st = ref["net.stem.0.weight"]
        if tuple(st.shape[1:]) != (13, 3, 3) or tuple(ref["net.final.weight"].shape[:2]) != (10, st.shape[0]):
            _refuse(f"full-resolution refiner with stem {tuple(st.shape)} / final "
                    f"{tuple(ref['net.final.weight'].shape)}: expected 13 in, 10 out")
        refiner = {"kind": "fullres", "hidden": int(st.shape[0]),
                   "despill": bool(float(ref["despill_flag"]) > 0.5),
                   "extra_dilations": [int(d) for d in ref["net.extra_dilations"].tolist()]
                   if "net.extra_dilations" in ref else []}
    bad = [k for k in sd if not k.startswith(("stage1.", "stage2.", "respill_heads.heads.", "respill_heads.refiner."))]
    if bad:
        _refuse(f"unexpected tensors {bad[:6]}")
    cfg = json.loads(json.dumps(ck["model_config"], default=list))
    meta = {"arch": "ck2", "size": str(int(run["img_size"])), "head": W.HEADS["ck2"],
            "refiner": json.dumps(refiner), "model_config": json.dumps(cfg),
            "train_defaults": json.dumps({k: run.get(k) for k in ("frames", "coarse_hint_quality",
                                                                   "first_hint_quality", "gt_hint_quality")})}
    return sd, meta


def _gf(sd: dict, run: dict) -> tuple[dict, dict]:
    if run.get("fg_mode") != "despill_color" or run.get("fg_head") != "analytic2":
        _refuse(f"GreenFormer run with fg_mode {run.get('fg_mode')!r}, fg_head {run.get('fg_head')!r}; this fork "
                f"runs analytic2 respill models (FG head predicting N, G and A)")
    if run.get("disable_refiner"):
        _refuse("GreenFormer run without its refiner")
    if any(k.startswith("alpha_edge.") for k in sd):
        _refuse("the checkpoint has the alpha edge module (alpha_edge.*), a head this fork does not run yet")
    checks = {"fg_decoder.classifier.weight": (9, 256, 1, 1), "alpha_decoder.classifier.weight": (1, 256, 1, 1),
              "refiner.stem.0.weight": (64, 13, 3, 3), "refiner.final.weight": (10, 64, 1, 1),
              "fg_decoder.film.weight": (512, 4), "encoder.model.patch_embed.proj.weight": (112, 4, 7, 7),
              "encoder.model.patch_embed.proj.cond.weight": (112, 4), "refiner.stem.0.cond.weight": (64, 4)}
    for k, shape in checks.items():
        if k not in sd or tuple(sd[k].shape) != shape:
            _refuse(f"{k}: expected {shape}, got {tuple(sd[k].shape) if k in sd else 'missing'}")
    size = int(run["img_size"])
    pe = tuple(sd["encoder.model.pos_embed"].shape)
    if pe[1] != (size // 4) ** 2:
        _refuse(f"position embedding {pe} does not match the run's img_size {size}")
    bad = [k for k in sd if not k.startswith(("encoder.", "alpha_decoder.", "fg_decoder.", "refiner."))]
    if bad:
        _refuse(f"unexpected tensors {bad[:6]}")
    extra = [int(d) for d in sd["refiner.extra_dilations"].tolist()] if "refiner.extra_dilations" in sd else []
    gf_config = {"encoder": run["encoder"], "img_size": size, "extra_dilations": extra}
    meta = {"arch": "gf", "size": str(size), "head": W.HEADS["gf"],
            "refiner": json.dumps({"kind": "greenformer", "hidden": 64, "extra_dilations": extra}),
            "gf_config": json.dumps(gf_config), "train_defaults": json.dumps({"hint": "every frame, no quality"})}
    return sd, meta


def convert(src: Path, dst: Path, run_config: Path | None = None) -> dict:
    run_config = run_config or src.parent / "run_config.json"
    run = json.loads(run_config.read_text())["args"]
    ck = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in ck["state_dict"].items()}
    if "model_config" in ck:
        sd, meta = _ck2(sd, run, ck)
    elif "fg_mode" in run:
        sd, meta = _gf(sd, run)
    else:
        _refuse(f"{src}: neither a train_ck2.py nor a train_despill_mix.py checkpoint")
    meta.update({"format": W.FORMAT, "format_version": W.FORMAT_VERSION, "source_run": src.parent.name,
                 "source_file": src.name, "source_epoch": str(ck.get("epoch")),
                 "converted_by": "tools/convert_checkpoint.py"})
    tensors = {k: v.detach().contiguous() for k, v in sd.items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    tmp = dst.with_suffix(".tmp")
    save_file(tensors, str(tmp), metadata=meta)
    os.replace(tmp, dst)
    n = sum(v.numel() * v.element_size() for v in tensors.values())
    return {"meta": meta, "tensors": len(tensors), "bytes": n, "sha256": W.sha256_file(dst)}


def register(entry: dict, registry: Path) -> None:
    data = json.loads(registry.read_text()) if registry.exists() else {"models": []}
    replaced = next((m for m in data["models"] if m["id"] == entry["id"]), None)
    if (replaced and replaced.get("default") and not entry.get("default")
            and (replaced["arch"], replaced.get("size")) == (entry["arch"], entry["size"])):
        entry = dict(entry, default=True)  # replacing the --arch / --size default keeps it the default
    models = [m for m in data["models"] if m["id"] != entry["id"]]
    if entry.get("default"):
        for m in models:
            if m["arch"] == entry["arch"] and m.get("size") == entry["size"]:
                m["default"] = False
    models.append(entry)
    data["models"] = models
    registry.write_text(json.dumps(data, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="training checkpoint (.pth)")
    ap.add_argument("dst", type=Path, help="output .safetensors")
    ap.add_argument("--run_config", type=Path, default=None, help="default: run_config.json next to src")
    ap.add_argument("--id", default=None, help="registry id (with --register)")
    ap.add_argument("--register", action="store_true", help="add or replace the entry in models.json")
    ap.add_argument("--default", action="store_true", help="make it the --arch / --size default")
    ap.add_argument("--description", default="")
    ap.add_argument("--force", action="store_true", help="overwrite dst")
    a = ap.parse_args()
    if a.dst.exists() and not a.force:
        raise SystemExit(f"{a.dst} exists (pass --force to overwrite)")
    r = convert(a.src, a.dst, a.run_config)
    m = r["meta"]
    print(f"wrote {a.dst}: {r['tensors']} tensors, {r['bytes'] / 1e9:.3f} GB, {m['arch']} {m['size']}, "
          f"refiner {m['refiner']}\n  sha256 {r['sha256']}")
    if a.register:
        if not a.id:
            raise SystemExit("--register needs --id")
        try:
            rel = a.dst.resolve().relative_to(ROOT).as_posix()  # forward slashes, also when written on Windows
        except ValueError:
            rel = str(a.dst.resolve())
        arch_name = {"ck2": "CorridorKey 2", "gf": "GreenFormer"}.get(m["arch"], m["arch"])
        entry = {"id": a.id, "arch": m["arch"], "size": int(m["size"]), "default": bool(a.default), "file": rel,
                 "sha256": r["sha256"], "description": a.description or f"{arch_name}, trained at {int(m['size'])}"}
        if m["arch"] == "ck2":
            entry["hint_quality"] = {"key": 0.5, "video": 0.75, "first-frame": 0.95}
        register(entry, REGISTRY)
        print(f"  registered as {a.id} in {REGISTRY}")


if __name__ == "__main__":
    main()
