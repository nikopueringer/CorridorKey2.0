from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from gui.frames import FrameSource, alpha_mode_of, to_cutout_checker8


def _checker(h, w, size=16):
    r, c = np.indices((h, w)) // size
    return np.where(((r + c) & 1) == 0, 0.72, 0.48).astype(np.float32)


def _enc(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _dec(x):
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def test_alpha_mode_reading():
    assert alpha_mode_of({"alpha_mode": "premultiplied"}) == "premultiplied"
    assert alpha_mode_of({"alpha": "premultiplied"}) == "premultiplied"
    assert alpha_mode_of({"alpha": "straight"}) == "straight"
    assert alpha_mode_of({}) == "straight" and alpha_mode_of(None) == "straight"


def test_video_premultiplied_composites_in_encoded_domain():
    h = w = 16
    rgb = np.array([0.8, 0.4, 0.2], np.float32)   # straight encoded colour (R,G,B)
    a = 0.5
    straight = np.zeros((h, w, 4), np.uint16)
    premult = np.zeros((h, w, 4), np.uint16)
    for i, ch in enumerate((2, 1, 0)):            # BGR order
        straight[:, :, ch] = round(rgb[i] * 65535)
        premult[:, :, ch] = round(rgb[i] * a * 65535)
    straight[:, :, 3] = premult[:, :, 3] = round(a * 65535)
    bg = _checker(h, w)[:, :, None]
    expect_straight = _enc(_dec(rgb[::-1]) * a + _dec(bg) * (1 - a))   # BGR (flipped to RGB below)
    expect_premult = _enc(_dec(rgb[::-1] * a + bg * (1 - a)))
    got_s = to_cutout_checker8(straight)
    got_p = to_cutout_checker8(premult, premultiplied=True)
    assert np.abs(got_s.astype(float) / 255 - expect_straight[..., ::-1]).max() < 0.01
    assert np.abs(got_p.astype(float) / 255 - expect_premult[..., ::-1]).max() < 0.01
    assert np.abs(got_s.astype(float) - got_p.astype(float)).max() > 4  # modes really differ


def test_float_premultiplied_composites_in_linear_light():
    h = w = 16
    rgb = np.array([0.5, 0.25, 0.1], np.float32)
    a = 0.25
    img = np.zeros((h, w, 4), np.float32)
    img[:, :, :3] = (rgb * a)[::-1]
    img[:, :, 3] = a
    bg = _dec(_checker(h, w))[:, :, None]
    expect = _enc(rgb[::-1] * a + bg * (1 - a))
    got = to_cutout_checker8(img, linear=True, premultiplied=True)
    assert np.abs(got.astype(float) / 255 - expect[..., ::-1]).max() < 0.01
    # Straight reading of the same pixels is visibly darker over the checker.
    straight = to_cutout_checker8(img, linear=True)
    assert straight.mean() < got.mean()


def test_frame_source_reads_manifest_alpha_mode(tmp_path):
    frames = tmp_path / "cut"
    frames.mkdir()
    img = np.zeros((16, 16, 4), np.uint8)
    img[:, :, :3] = 100
    img[:, :, 3] = 128
    cv2.imwrite(str(frames / "frame_000001.png"), img)
    entry = {"frame_count": 1, "alpha_mode": "premultiplied"}
    src = FrameSource(frames, cutout=True, manifest_entry=entry)
    assert src.alpha_mode == "premultiplied"
    plain = FrameSource(frames, cutout=True)
    assert plain.alpha_mode == "straight"
    p, s = src.read(0), plain.read(0)
    assert p.shape == s.shape == (16, 16, 3)
    assert not np.array_equal(p, s)
    expect = to_cutout_checker8(img, premultiplied=True)
    assert np.array_equal(p, expect)
