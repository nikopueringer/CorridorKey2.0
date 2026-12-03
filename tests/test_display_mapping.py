"""OpenDRT adapter checks. No model weights or GPU are needed."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import pytest

from corridorkey.display_mapping import PRESETS, SOURCE_SHA256, map_scene_to_display
from corridorkey.camera_color import encode_from_working
from gui.frames import _camera_display8


def test_upstream_dctl_is_unmodified_and_pinned():
    path = Path(__file__).resolve().parents[1] / "third_party/opendrt/OpenDRT.dctl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA256


@pytest.mark.parametrize("preset", ["opendrt_base", "opendrt_standard"])
def test_grey_ramp_matches_upstream_neutral_tonescale_constraints(preset):
    # Independently evaluate the reference's neutral-axis constraints in float64.
    # There are no hue/purity adjustments on this axis. This also catches an
    # accidental extra sRGB encoding, wrong surround, or wrong input transfer.
    x = np.geomspace(.001, 64, 257)
    toe, contrast, offset = .003, 1.66, .005
    inverse_toe = lambda y: (y + np.sqrt(y * (4 * toe + y))) / 2
    s0 = inverse_toe(.1)
    s10 = (.18 + offset) * (s0 ** (-1 / contrast) - 1)
    m1 = 1 / (128 / (128 + s10)) ** contrast
    m2 = inverse_toe(m1)
    s = (.18 + offset) * ((s0 / m2) ** (-1 / contrast) - 1)
    y = ((x + offset) / (x + offset + s)) ** (contrast / 1.1) * m2
    expected = np.clip(y * y / (y + toe), 0, 1) ** (1 / 2.2)
    rgb = np.repeat(x[:, None], 3, axis=1).astype(np.float32)
    mapped = map_scene_to_display(rgb, preset)
    np.testing.assert_allclose(mapped, np.repeat(expected[:, None], 3, axis=1), atol=2e-5, rtol=0)
    assert (np.diff(mapped[:, 0]) > 0).all()


def test_camera_preview_retains_highlight_separation_and_raw_bypass():
    linear = np.repeat(np.array([1, 2, 4, 8, 16], np.float32)[None, :, None], 3, -1)
    codes = encode_from_working(linear, "sony_slog3_sgamut3_cine")
    saved = codes.copy()
    legacy = _camera_display8(codes, "sony_slog3_sgamut3_cine", True)
    mapped = _camera_display8(codes, "sony_slog3_sgamut3_cine", "opendrt_base")
    raw = _camera_display8(codes, "sony_slog3_sgamut3_cine", False)
    assert np.all(legacy == 255)
    assert (np.diff(mapped[0, :, 0].astype(int)) > 0).all()
    assert mapped.max() < 255
    np.testing.assert_array_equal(raw, (np.clip(codes, 0, 1) * 255 + .5).astype(np.uint8))
    np.testing.assert_array_equal(codes, saved)


@pytest.mark.parametrize("preset", list(PRESETS))
def test_signed_wide_gamut_is_not_clipped_before_mapping(preset):
    rgb = np.array([[[-.1, .18, 4], [4, -.1, .2], [.2, 4, -.1], [16, 16, 16]]], np.float32)
    saved = rgb.copy()
    mapped = map_scene_to_display(rgb, preset)
    assert np.isfinite(mapped).all()
    assert mapped.min() >= 0 and mapped.max() <= 1
    assert not np.allclose(mapped, map_scene_to_display(np.clip(rgb, 0, 1), preset))
    np.testing.assert_array_equal(rgb, saved)


def test_presets_are_distinct_and_thread_safe():
    rgb = np.random.default_rng(7).uniform(-.1, 16, (128, 3)).astype(np.float32)
    presets = list(PRESETS)
    reference = {p: map_scene_to_display(rgb, p) for p in presets}
    for index, preset in enumerate(presets):
        for other in presets[index + 1:]:
            assert not np.allclose(reference[preset], reference[other])
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [(p, pool.submit(map_scene_to_display, rgb, p)) for p in presets * 4]
        for preset, job in jobs:
            np.testing.assert_array_equal(job.result(), reference[preset])


def test_invalid_input_is_reported_instead_of_silently_clipped():
    with pytest.raises(ValueError, match="non-finite"):
        map_scene_to_display(np.array([[np.nan, 0, 1]]))
    with pytest.raises(ValueError, match="3 channels"):
        map_scene_to_display(np.zeros((2, 4)))
    with pytest.raises(ValueError, match="Unknown"):
        map_scene_to_display(np.zeros((2, 3)), "unknown")


def test_multithreaded_frame_matches_pixel_results():
    patches = np.array([[.1, .3, 4], [-.1, 2, .8], [8, 4, 2]], np.float32)
    image = np.tile(patches, (256, 512, 1))  # exercise >262144-pixel branch
    expected = np.tile(map_scene_to_display(patches), (256, 512, 1))
    np.testing.assert_array_equal(map_scene_to_display(image), expected)
