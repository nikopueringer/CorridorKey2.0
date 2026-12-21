#!/usr/bin/env python3
"""End to end: a short clip through every supported mix of model, size, fit and hint, and every unsupported mix
through the command line.

Supported runs (each checked for exit 0, every expected output sequence with the right frame count, and the
source resolution): CK2 1024 / 2048 x fit square / native x hint none / key / first-frame / video (with respill
auto + black + #ff8800 and the hint output), the refiner model, GreenFormer 1024 / 2048 x key / video, and the stock
weights. Unsupported mixes: tests/test_options.py's list, each run through infer.py, which must exit with code 2
and print its message. EXR output (no ffmpeg needed), --hann_chunk 8, each run capped to --mem_fraction of the GPU.

  venv/bin/python tests/e2e/prepare.py --video clip.mp4 --out /tmp/e2e
  venv/bin/python tests/e2e/run_matrix.py --data /tmp/e2e --out /tmp/e2e/runs
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
PY = sys.executable


def supported(data: Path):
    hint_args = {"none": [], "key": ["--screen", "auto"], "first-frame": ["--hint_first_frame", str(data / "first.png")],
                 "video": ["--hint_video", str(data / "matte")]}
    colours = ["--respill", "auto", "black", "#ff8800"]
    runs = []
    for model in ("ck2-1024", "ck2-2048"):
        for fit in ("square", "native"):
            for hint in ("none", "key", "first-frame", "video"):
                outs = ["--outputs", "alpha", "fg"] + (["hint"] if hint != "none" else [])
                extra = ["--save_parts"] if (model, fit, hint) == ("ck2-2048", "square", "key") else []
                # (ck2-2048 has the full-resolution refiner with the despill correction; ck2-1024 has none)
                runs.append((f"{model}_{fit}_{hint}", ["--model", model, "--fit", fit, "--hint", hint,
                                                        *hint_args[hint], *colours, *outs, *extra], True))
    for model in ("gf-1024", "gf-2048"):
        for hint in ("key", "video"):
            extra = ["--save_parts"] if (model, hint) == ("gf-2048", "key") else []
            runs.append((f"{model}_{hint}", ["--model", model, "--hint", hint, *hint_args[hint], *colours,
                                             "--outputs", "alpha", "fg", "hint", *extra], False))
    # low-VRAM mode: ck2-2048's refiner runs in stripes
    runs.append(("ck2-2048_square_key_lowvram", ["--model", "ck2-2048", "--fit", "square", "--hint", "key", *colours,
                                                 "--outputs", "alpha", "fg", "hint", "--save_parts", "--low_vram"], True))
    # --size auto: no model flags on a 960 x 540 clip -> the 1024 models; on 1920 x 1080 -> the 2048 ones
    runs.append(("auto_ck2_small", ["--hint", "key", "--outputs", "alpha", "fg"], True))
    runs.append(("auto_gf_small", ["--arch", "gf", "--outputs", "alpha", "fg"], False))
    runs.append(("auto_ck2_hd", ["--hint", "key", "--outputs", "alpha", "fg"], True))
    runs.append(("stock_none", ["--model", "stock", "--outputs", "alpha", "fg"], True))
    runs.append(("stock_first-frame", ["--model", "stock", "--hint_first_frame", str(data / "first.png"),
                                       "--outputs", "alpha", "fg", "hint"], True))
    return runs


def expected(name: str, argv: list) -> dict:
    exp = {"alpha": 10, "fg": 10}
    if "black" in argv:
        exp.update({"fg_black": 10, "fg_ff8800": 10})
    if "hint" in argv:
        exp["hint"] = 1 if name.endswith("first-frame") else 10
    if "--save_parts" in argv:
        exp.update({"parts_N": 10, "parts_G": 10, "parts_alpha": 10})
    return exp


AUTO = {"auto_ck2_small": ("clip_small", (540, 960), "-> the 1024 model"),
        "auto_gf_small": ("clip_small", (540, 960), "-> the 1024 model"),
        "auto_ck2_hd": ("clip", (1080, 1920), "-> the 2048 model")}


def check_outputs(out: Path, exp: dict, shape=(1080, 1920), clip="clip") -> list[str]:
    import cv2
    problems = []
    for suffix, n in exp.items():
        d = out / f"{clip}_{suffix}_exr"
        files = sorted(glob.glob(str(d / "*.exr")))
        if len(files) != n:
            problems.append(f"{d.name}: {len(files)} frames, expected {n}")
            continue
        im = cv2.imread(files[0], cv2.IMREAD_UNCHANGED)
        if im is None or im.shape[:2] != tuple(shape):
            problems.append(f"{d.name}: shape {None if im is None else im.shape}")
    extra = sorted({os.path.basename(p)[len(clip) + 1:-len("_exr")] for p in glob.glob(str(out / f"{clip}_*_exr"))}
                   - set(exp))
    if extra:
        problems.append(f"unexpected outputs {extra}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mem_fraction", type=float, default=0.28)
    ap.add_argument("--only", default=None, help="comma-separated substrings: run only matching runs")
    ap.add_argument("--skip_supported", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    if not a.skip_supported:
        for name, argv, ck2 in supported(a.data):
            if a.only and not any(s in name for s in a.only.split(",")):
                continue
            out = a.out / name
            clip, shape, must_log = AUTO.get(name, ("clip", (1080, 1920), None))
            cmd = [PY, str(ROOT / "tests/e2e/capped.py"), str(a.mem_fraction), "infer.py", "--input",
                   str(a.data / clip), "--output_dir", str(out), "--output_format", "exr", *argv]
            if ck2:
                cmd += ["--hann_chunk", "8", "--hann_stride", "4"]
            t = time.time()
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            log = p.stdout + p.stderr
            (a.out / f"{name}.log").write_text(" ".join(cmd) + "\n\n" + log)
            peak = [ln.split()[1:] for ln in log.splitlines() if ln.startswith("PEAK_GB")]
            problems = ([f"exit {p.returncode}: {log.strip().splitlines()[-1] if log.strip() else ''}"]
                        if p.returncode else check_outputs(out, expected(name, argv), shape, clip))
            if must_log and must_log not in log:
                problems.append(f"log lacks {must_log!r}")
            r = {"run": name, "ok": not problems, "seconds": round(time.time() - t, 1),
                 "peak_gb": peak[-1] if peak else None, "problems": problems}
            results.append(r)
            print(f"{'PASS' if r['ok'] else 'FAIL'} {name} ({r['seconds']} s, peak {r['peak_gb']} GB) "
                  f"{'; '.join(problems)}", flush=True)
    from test_options import REFUSED
    for argv, message in REFUSED:
        cmd = [PY, "infer.py", "--input", str(a.data / "clip"), "--output_dir", str(a.out / "refused"), *argv]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        err = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ""
        ok = p.returncode == 2 and message in p.stderr
        results.append({"run": "refused: " + " ".join(argv), "ok": ok, "message": err})
        print(f"{'PASS' if ok else 'FAIL'} refused {' '.join(argv) or '(no flags)'} -> {err}", flush=True)
    (a.out / "results.json").write_text(json.dumps(results, indent=1))
    bad = [r["run"] for r in results if not r["ok"]]
    print(f"\n{len(results) - len(bad)}/{len(results)} passed" + (f"; failed: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
