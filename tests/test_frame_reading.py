"""Frame-folder reading: 16-bit PNG / TIFF at full precision, 8-bit files exactly as upstream read them (CPU)."""
import os

import cv2
import numpy as np

from corridorkey import video_io as V


def _upstream_read(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)                      # upstream's 8-bit reading
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def test_8bit_files_unchanged(tmp_path):
    rng = np.random.default_rng(0)
    img8 = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    for ext in ("png", "jpg", "tif", "webp"):
        p = str(tmp_path / f"f.{ext}")
        cv2.imwrite(p, img8)
        assert np.array_equal(V.read_image_rgb(p), _upstream_read(p)), ext


def test_16bit_kept(tmp_path):
    rng = np.random.default_rng(1)
    img16 = rng.integers(0, 65536, (20, 30, 3), dtype=np.uint16)
    for ext in ("png", "tif"):
        p = str(tmp_path / f"f.{ext}")
        cv2.imwrite(p, img16)
        got = V.read_image_rgb(p)
        want = img16[..., ::-1].astype(np.float32) / 65535.0
        assert got.dtype == np.float32 and np.array_equal(got, want), ext
        assert np.abs(got - _upstream_read(p)).max() > 1e-3        # upstream rounded it to 8 bits


def test_16bit_gray_and_alpha(tmp_path):
    g = np.full((8, 8), 30000, np.uint16)
    cv2.imwrite(str(tmp_path / "g.png"), g)
    assert np.allclose(V.read_image_rgb(str(tmp_path / "g.png")), 30000 / 65535.0)
    rgba = np.zeros((8, 8, 4), np.uint16)
    rgba[..., 1] = 40000
    rgba[..., 3] = 65535
    cv2.imwrite(str(tmp_path / "a.png"), rgba)
    got = V.read_image_rgb(str(tmp_path / "a.png"))
    assert got.shape == (8, 8, 3) and np.allclose(got[..., 1], 40000 / 65535.0)


def test_frame_paths_include_tiff_and_webp(tmp_path):
    for n in ("a.tif", "b.tiff", "c.webp", "d.png", "notes.txt"):
        (tmp_path / n).write_bytes(b"")
    assert [os.path.basename(p) for p in V.frame_paths(str(tmp_path))] == ["a.tif", "b.tiff", "c.webp", "d.png"]
