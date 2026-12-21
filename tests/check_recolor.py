#!/usr/bin/env python3
"""recolor.py from saved N / G against the same colours made directly by infer.py.

For each model: infer.py --respill <colours> --save_parts (EXR, float and half parts), then recolor.py with the same
colours; every frame of every colour is compared (fg; with alpha, cutout). Reports the largest difference relative
to max(1, |value|) per run: float parts should agree to float rounding, half parts to half precision.

  venv/bin/python tests/check_recolor.py --data /tmp/e2e --out /tmp/recolor
"""
import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
COLOURS = ["black", "grey", "#ff8800", "1,0.25,0.1", "hsk:0.6,0.8,1.5"]


def run(cmd, log):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    Path(log).write_text(" ".join(cmd) + "\n\n" + p.stdout + p.stderr)
    if p.returncode:
        raise SystemExit(f"failed: {' '.join(cmd)} (see {log})")


def worst(a_dir: str, b_dir: str) -> tuple[float, float, int]:
    fa, fb = sorted(glob.glob(a_dir + "/*.exr")), sorted(glob.glob(b_dir + "/*.exr"))
    assert len(fa) == len(fb) > 0, (a_dir, len(fa), len(fb))
    rel = ab = 0.0
    for x, y in zip(fa, fb):
        a = cv2.imread(x, cv2.IMREAD_UNCHANGED).astype(np.float64)
        b = cv2.imread(y, cv2.IMREAD_UNCHANGED).astype(np.float64)
        d = np.abs(a - b)
        ab = max(ab, float(d.max()))
        rel = max(rel, float((d / np.maximum(1.0, np.abs(a))).max()))
    return rel, ab, len(fa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["ck2-2048", "gf-2048"])
    a = ap.parse_args()
    ok = True
    for model in a.models:
        for dtype in ("float", "half"):
            out = Path(a.out) / f"{model}_{dtype}"
            direct, re = out / "direct", out / "recolor"
            fit = ["--fit", "square", "--hann_chunk", "8", "--hann_stride", "4"] if model.startswith("ck2") else []
            run([PY, "tests/e2e/capped.py", "0.28", "infer.py", "--model", model, *fit, "--hint", "key",
                 "--input", f"{a.data}/clip", "--output_dir", str(direct), "--output_format", "exr", "--exr_dtype",
                 dtype, "--outputs", "alpha", "fg", "cutout", "--respill", *COLOURS, "--save_parts"],
                f"{out}_infer.log")
            run([PY, "recolor.py", "--parts", str(direct / "clip"), "--respill", *COLOURS, "--output_dir", str(re),
                 "--outputs", "fg", "cutout", "--exr_dtype", "float"], f"{out}_recolor.log")
            for d in sorted(glob.glob(str(re / "clip_*_exr"))):
                name = os.path.basename(d)
                rel, ab, n = worst(str(direct / name), d)
                lim = 1e-5 if dtype == "float" else 1e-2   # half: 11-bit mantissa, times (1 + 2 m)
                good = rel <= lim
                ok &= good
                print(f"{'PASS' if good else 'FAIL'} {model} parts {dtype}: {name} ({n} frames) max relative "
                      f"{rel:.2e}, max absolute {ab:.2e} (limit {lim:g})", flush=True)
    print("RECOLOR", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
