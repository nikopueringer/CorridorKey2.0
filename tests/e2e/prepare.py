#!/usr/bin/env python3
"""A short test clip and hint mattes for the end-to-end matrix.

OUT/clip/      N PNG frames of a video (display-coded, like a normal frame folder)
OUT/first.png  a first-frame matte (the HSV green key of frame 0 at the source size)
OUT/matte/     the same key for every frame (a full hint sequence)
OUT/clip_small/  the same frames at half size (960 x 540: both sides <= 1024, so --size auto picks the 1024 models)

  venv/bin/python tests/e2e/prepare.py --video clip.mp4 --out /tmp/e2e
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2  # noqa: E402

from corridorkey_respill.hints import GREEN_KEY, hsv_key  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("clip", "matte", "clip_small"):
        (out / d).mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    for i in range(a.frames):
        ok, bgr = cap.read()
        assert ok
        cv2.imwrite(str(out / "clip" / f"clip_{i:04d}.png"), bgr)
        cv2.imwrite(str(out / "clip_small" / f"clip_{i:04d}.png"),
                    cv2.resize(bgr, (bgr.shape[1] // 2, bgr.shape[0] // 2), interpolation=cv2.INTER_AREA))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
        key = (hsv_key(rgb, *GREEN_KEY) * 255).astype("uint8")
        cv2.imwrite(str(out / "matte" / f"matte_{i:04d}.png"), key)
        if i == 0:
            cv2.imwrite(str(out / "first.png"), key)
    cap.release()
    print(f"wrote {a.frames} frames + mattes to {out} ({os.path.basename(a.video)} from frame {a.start})")


if __name__ == "__main__":
    main()
