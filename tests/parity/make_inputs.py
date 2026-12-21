#!/usr/bin/env python3
"""Inputs for the trainer-vs-fork comparison: T frames of a real clip at S x S, in linear light, and their key.

Writes into OUT/S/: inputs.npz (lin (T, 3, S, S) linear fp32, key (T, 1, S, S)), frames/*.exr (the same linear
frames, float EXR, for runs through infer.py with --frame_dir_linear) and hint/*.png (the key, 16-bit).

  venv/bin/python tests/parity/make_inputs.py --video clip.mp4 --start 100 --frames 4 --size 2048 --out /tmp/parity
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from corridorkey_respill import encoding as enc  # noqa: E402
from corridorkey_respill.fit import video_frame_linear  # noqa: E402
from corridorkey_respill.hints import KeyHint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--screen", default="green")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    lins = []
    for _ in range(a.frames):
        ok, f = cap.read()
        assert ok, "decode failed"
        t = torch.from_numpy(video_frame_linear(f).transpose(2, 0, 1))[None]
        lins.append(enc.resize_linear(t, (a.size, a.size))[0])
    cap.release()
    lin = torch.stack(lins).float()
    key = KeyHint(a.screen).from_linear(lin)
    out = Path(a.out) / str(a.size)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "hint").mkdir(parents=True, exist_ok=True)
    np.savez(out / "inputs.npz", lin=lin.numpy(), key=key.numpy())
    for i in range(a.frames):
        bgr = lin[i].numpy().transpose(1, 2, 0)[:, :, ::-1]
        cv2.imwrite(str(out / "frames" / f"f_{i:04d}.exr"), np.ascontiguousarray(bgr),
                    [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT])
        cv2.imwrite(str(out / "hint" / f"h_{i:04d}.png"), (key[i, 0].numpy() * 65535 + 0.5).astype(np.uint16))
    print(f"wrote {out}: {a.frames} frames {a.size}x{a.size}, key covers {float(key.mean()):.1%}")


if __name__ == "__main__":
    main()
