"""recolor.py on small synthetic parts (CPU): the file names infer.py would write, FG(m) = N + m (G - N) in every
pixel, and a refusal when the part folders differ in length."""
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import recolor  # noqa: E402
from corridorkey_respill.light import parse_respill  # noqa: E402

H, W, T = 6, 8, 2


def write_parts(prefix, rng):
    n = rng.uniform(0.0, 1.5, (T, H, W, 3)).astype(np.float32)        # scene-linear, HDR included
    g = rng.uniform(0.0, 1.5, (T, H, W, 3)).astype(np.float32)
    a = rng.uniform(0.0, 1.0, (T, H, W)).astype(np.float32)
    for part, data in (("N", n), ("G", g), ("alpha", a)):
        d = f"{prefix}_parts_{part}_exr"
        os.makedirs(d)
        for t in range(T):
            img = data[t][..., ::-1] if data.ndim == 4 else data[t]    # OpenCV writes BGR
            assert cv2.imwrite(os.path.join(d, f"parts_{part}_{t:06d}.exr"), np.ascontiguousarray(img),
                               [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT])
    return n, g, a


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["recolor.py", *args])
    recolor.main()


def frames(folder):
    files = sorted(f for f in os.listdir(folder) if f.endswith(".exr"))
    return [cv2.imread(os.path.join(folder, f), cv2.IMREAD_UNCHANGED) for f in files]


def test_colours_are_the_formula(monkeypatch, tmp_path):
    prefix = str(tmp_path / "out" / "shot")
    n, g, a = write_parts(prefix, np.random.default_rng(0))
    out = tmp_path / "recolor"
    run(monkeypatch, "--parts", prefix, "--respill", "black", "ff8800", "1,0.5,0.25", "--output_dir", str(out),
        "--outputs", "fg", "cutout", "--output_format", "exr", "--exr_dtype", "float")
    assert sorted(os.listdir(out)) == ["shot_cutout_black_exr", "shot_cutout_ff8800_exr", "shot_cutout_rgb1_0.5_0.25_exr",
                                       "shot_fg_black_exr", "shot_fg_ff8800_exr", "shot_fg_rgb1_0.5_0.25_exr"]
    for spec in ("black", "ff8800", "1,0.5,0.25"):
        r = parse_respill(spec)
        want = n + np.asarray(r.m, np.float32) * (g - n)                # FG(m), linear
        got = np.stack([f[..., ::-1] for f in frames(out / f"shot_fg_{r.tag}_exr")])
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        cut = np.stack(frames(out / f"shot_cutout_{r.tag}_exr"))
        np.testing.assert_allclose(cut[..., 3], a, atol=1e-6)            # the matte rides along unchanged


def test_parts_of_different_lengths_are_refused(monkeypatch, tmp_path):
    prefix = str(tmp_path / "out" / "shot")
    write_parts(prefix, np.random.default_rng(1))
    g_dir = f"{prefix}_parts_G_exr"
    os.remove(os.path.join(g_dir, sorted(os.listdir(g_dir))[-1]))
    with pytest.raises(SystemExit, match="differ in length"):
        run(monkeypatch, "--parts", prefix, "--respill", "grey", "--output_dir", str(tmp_path / "r"))
