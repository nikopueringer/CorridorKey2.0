#!/usr/bin/env python3
"""--fit square vs --fit native on real 16:9 clips, for choosing the default.

For each clip and CK2 model: infer.py twice (square, native) on a centred segment, key hint (--screen auto), EXR.
Per pair it reports:
  * time per frame and peak GPU memory;
  * how far the two mattes differ (/255), over the whole frame and over the edge band (pixels where either matte is
    between 0.02 and 0.98, dilated 8 px);
  * frame-to-frame matte change in the edge band (/255) for each fit: both see the same motion, so the steadier
    fit has the lower number;
and writes contact sheets: full frames (plate, the two mattes, their difference, the two composites over grey) and
1:1 crops around the largest disagreement.

  venv/bin/python tests/fit_compare.py --clips clip1.mp4 clip2.mp4 --frames 24 --out out_fit_compare
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def read_seq(d, rgb):
    fs = sorted(glob.glob(os.path.join(d, "*.exr")))
    out = []
    for f in fs:
        im = cv2.imread(f, cv2.IMREAD_UNCHANGED).astype(np.float32)
        out.append(im[..., ::-1] if rgb else im)
    return np.stack(out)


def read_plate(video, start, n):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    fr = []
    for _ in range(n):
        ok, f = cap.read()
        assert ok
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
    cap.release()
    return np.stack(fr)


def comp(fg_lin, alpha, grey=0.18):
    return srgb(fg_lin * alpha[..., None] + grey * (1 - alpha[..., None]))


def to8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", default=["ck2-2048", "ck2-1024"])
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for clip in a.clips:
        cname = Path(clip).stem
        cap = cv2.VideoCapture(clip)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        start = max(total - a.frames, 0) // 2           # infer.py --start_mode middle
        plate = read_plate(clip, start, a.frames)
        H, W = plate.shape[1:3]
        for model in a.models:
            res = {}
            for fit in ("square", "native"):
                out = a.out / "runs" / f"{cname}_{model}_{fit}"
                cmd = [PY, "tests/e2e/capped.py", "0.28", "infer.py", "--model", model, "--fit", fit, "--hint", "key",
                       "--input", clip, "--num_frames", str(a.frames), "--start_mode", "middle", "--output_dir",
                       str(out), "--output_format", "exr", "--outputs", "alpha", "fg", "--hann_chunk", "8",
                       "--hann_stride", "4"]
                t = time.time()
                p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                Path(f"{out}.log").write_text(" ".join(cmd) + "\n\n" + p.stdout + p.stderr)
                if p.returncode:
                    raise SystemExit(f"failed: {out}.log")
                peak = re.findall(r"PEAK_GB (\S+)", p.stdout)
                screen = re.findall(r"--screen auto: (\w+)", p.stdout)
                res[fit] = {"alpha": np.clip(read_seq(glob.glob(f"{out}/*_alpha_exr")[0], False), 0, 1),
                            "fg": read_seq(glob.glob(f"{out}/*_fg_exr")[0], True),
                            "s_per_frame": (time.time() - t) / a.frames, "peak_gb": float(peak[-1]) if peak else None,
                            "screen": screen[0] if screen else "?"}
            sq, na = res["square"]["alpha"], res["native"]["alpha"]
            soft = ((sq > 0.02) & (sq < 0.98)) | ((na > 0.02) & (na < 0.98))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            band = np.stack([cv2.dilate(s.astype(np.uint8), k) > 0 for s in soft])
            d = np.abs(sq - na) * 255

            def flicker(x):
                f = np.abs(np.diff(x, axis=0)) * 255
                return float(f[band[1:]].mean())
            row = {"clip": cname, "size": f"{W}x{H}", "model": model, "screen": res["square"]["screen"],
                   "alpha_diff_all": float(d.mean()), "alpha_diff_edges": float(d[band].mean()),
                   "edge_share": float(band.mean()),
                   "flicker_square": flicker(sq), "flicker_native": flicker(na),
                   "s_per_frame_square": res["square"]["s_per_frame"], "s_per_frame_native": res["native"]["s_per_frame"],
                   "peak_gb_square": res["square"]["peak_gb"], "peak_gb_native": res["native"]["peak_gb"]}
            summary.append(row)
            print(json.dumps(row), flush=True)
            # contact sheet: 3 frames, 6 panels each, at half size
            sheet_rows = []
            for t in (0, a.frames // 2, a.frames - 1):
                panels = [label(to8(plate[t]), "plate"),
                          label(to8(np.repeat(sq[t][..., None], 3, 2)), "square alpha"),
                          label(to8(np.repeat(na[t][..., None], 3, 2)), "native alpha"),
                          label(to8(np.repeat(np.clip(d[t] / 32, 0, 1)[..., None], 3, 2)), "|diff| x8"),
                          label(to8(comp(res["square"]["fg"][t], sq[t])), "square comp"),
                          label(to8(comp(res["native"]["fg"][t], na[t])), "native comp")]
                small = [cv2.resize(p_, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for p_ in panels]
                sheet_rows.append(np.concatenate([np.concatenate(small[:3], 1), np.concatenate(small[3:], 1)], 0))
            sheet = np.concatenate(sheet_rows, 0)
            cv2.imwrite(str(a.out / f"{cname}_{model}_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            # 1:1 crops (512 px) around the largest disagreement of the middle frame
            t = a.frames // 2
            blur = cv2.blur(d[t], (64, 64))
            y, x = np.unravel_index(np.argmax(blur), blur.shape)
            c = 256
            y0, x0 = int(np.clip(y - c, 0, H - 2 * c)), int(np.clip(x - c, 0, W - 2 * c))
            crop = lambda im: im[y0:y0 + 2 * c, x0:x0 + 2 * c]  # noqa: E731
            crops = [label(to8(crop(plate[t])), "plate"),
                     label(to8(crop(comp(res["square"]["fg"][t], sq[t]))), "square"),
                     label(to8(crop(comp(res["native"]["fg"][t], na[t]))), "native"),
                     label(to8(np.repeat(crop(sq[t])[..., None], 3, 2)), "square alpha"),
                     label(to8(np.repeat(crop(na[t])[..., None], 3, 2)), "native alpha")]
            cv2.imwrite(str(a.out / f"{cname}_{model}_crops.png"),
                        cv2.cvtColor(np.concatenate(crops, 1), cv2.COLOR_RGB2BGR))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
