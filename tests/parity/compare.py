#!/usr/bin/env python3
"""Mean and maximum difference per output between two result files, in /255 of the trainer's metric space:
alpha clamped to [0, 1]; colours in the datasets' 2.2 gamma (CK2's asinh outputs decoded to linear first; EXR
outputs read as linear). Each input is a .npz from trainer_side.py / fork_side.py or a folder of infer.py EXR outputs.

  python tests/parity/compare.py ref.npz fork.npz --label "ck2-2048 network"
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402

KNEE, REF = 0.008, 16.0


def asinh_to_linear(y):
    return np.sinh(np.clip(y, -2.0, 2.0) * np.arcsinh(REF / KNEE)) * KNEE


def to22(lin):
    return np.clip(lin, 0.0, None) ** (1 / 2.2)


def load(path: str, gf: bool) -> dict:
    """-> {'alpha' (T, H, W), 'A' / 'N' / 'G' (T, 3, H, W) in the 2.2 gamma, [0, 1]}. gf: a .npz holds GreenFormer
    colours (already 2.2); otherwise CK2 colours (asinh). A folder holds infer.py's EXR outputs (linear)."""
    if os.path.isdir(path):              # <dir>/*_alpha_exr, *_fg_exr, *_parts_N_exr, *_parts_G_exr
        import cv2

        def seq(suffix, rgb):
            d = sorted(glob.glob(os.path.join(path, f"*_{suffix}_exr")))
            d = [x for x in d if not x.endswith(f"parts_{suffix}_exr")]
            assert len(d) == 1, (suffix, d)
            fr = [cv2.imread(f, cv2.IMREAD_UNCHANGED).astype(np.float32) for f in sorted(glob.glob(d[0] + "/*.exr"))]
            a = np.stack(fr)
            return np.ascontiguousarray(a[..., ::-1].transpose(0, 3, 1, 2)) if rgb else a
        return {"alpha": np.clip(seq("alpha", False), 0, 1), "A": np.clip(to22(seq("fg", True)), 0, 1),
                "N": np.clip(to22(seq("parts_N", True)), 0, 1), "G": np.clip(to22(seq("parts_G", True)), 0, 1)}
    d = np.load(path)
    alpha = np.clip(d["alpha"][:, 0], 0, 1)
    if gf:
        return {"alpha": alpha, **{k: np.clip(d[k], 0, 1) for k in ("A", "N", "G")}}
    return {"alpha": alpha, **{k: np.clip(to22(asinh_to_linear(d[k].astype(np.float64))), 0, 1)
                               for k in ("A", "N", "G")}}


def compare(a: dict, b: dict) -> dict:
    out = {}
    for k in ("alpha", "A", "N", "G"):
        d = np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)) * 255.0
        out[k] = {"mean": float(d.mean()), "max": float(d.max()), "over_1": float((d > 1.0).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--label", default="")
    ap.add_argument("--gf", action="store_true", help="the .npz files hold GreenFormer outputs (colours already 2.2)")
    ap.add_argument("--json", default=None, help="append the result as one JSON line")
    a = ap.parse_args()
    la, lb = load(a.a, a.gf), load(a.b, a.gf)
    r = compare(la, lb)
    print(f"{a.label}: " + "  ".join(f"{k} mean {v['mean']:.4f} max {v['max']:.3f} (>1/255: {v['over_1']:.2%})"
                                      for k, v in r.items()))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps({"label": a.label, "a": a.a, "b": a.b, **r}) + "\n")


if __name__ == "__main__":
    main()
