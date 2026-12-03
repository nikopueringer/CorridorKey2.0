"""Engine features: model_scale, despill colour/method, premultiplied cutout,
explicit frame range and render estimates (synthetic data, CPU only)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import cv2
import pytest
import torch

from corridorkey import color_utils as cu
from corridorkey import despill, runtime
from corridorkey.video_io import (
    probe_frame_dir_meta, probe_video_meta, resolve_frame_range)


def _scaled_case(strength=0.0):
    # Native 8x12 output, model at 0.5 -> 4x6 padded to 8x8 (pad l1 r1 t2 b2).
    rgb = torch.full((1, 3, 4, 6), 0.5)
    logits = torch.zeros(1, 4, 8, 8)
    logits[:, 0, 2:6, 1:7] = 0.8
    logits[:, 1:4, 2:6, 1:7] = cu.linear_to_asinh(rgb)
    meta = {"model_native_hw": (4, 6), "output_hw": (8, 12), "pad": (1, 1, 2, 2),
            "despill_strength": strength, "cutout_linear": False}
    return meta, logits, torch.full((3, 8, 12), .5)


def test_scaled_render_upsamples_to_native_size():
    meta, logits, checker = _scaled_case()
    outputs = {"alpha", "fg", "cutout", "checker"}
    exr = runtime._render_predictions_exr_torch(meta, outputs, checker, logits)
    assert exr["alpha"].shape == (1, 8, 12, 1)
    assert exr["fg"].shape == (1, 8, 12, 3)
    assert exr["cutout"].shape == (1, 8, 12, 4)
    assert exr["checker"].shape == (1, 8, 12, 3)
    np.testing.assert_allclose(exr["alpha"], 0.8, atol=1e-5)
    assert exr["alpha"].min() >= 0 and exr["alpha"].max() <= 1
    video = runtime._render_predictions_torch(meta, outputs, checker, logits)
    assert video["fg"].shape == (1, 8, 12, 3) and video["fg"].dtype == np.uint16
    assert video["cutout"].shape == (1, 8, 12, 4)
    foreground = runtime._processed_foreground_torch(meta, logits)
    assert tuple(foreground.shape) == (1, 3, 8, 12)
    np.testing.assert_allclose(foreground.numpy(), 0.5, atol=1e-4)


def test_scaled_alpha_bicubic_is_clamped():
    meta, logits, checker = _scaled_case()
    logits[:, 0] = 0.0
    logits[:, 0, 3:5, 3:5] = 1.0  # sharp edge would overshoot with bicubic
    alpha = runtime._render_predictions_exr_torch(meta, {"alpha"}, checker, logits)["alpha"]
    assert alpha.min() >= 0.0 and alpha.max() <= 1.0


@pytest.mark.parametrize("scale", [0.1, 0.24, 1.01, 2.0, float("nan"), float("inf"), 0.0, -1.0])
def test_model_scale_validation_rejects_bad_values(scale):
    with pytest.raises(ValueError, match="model_scale"):
        runtime.InferenceConfig(model_scale=scale).validate()


@pytest.mark.parametrize("scale", [0.25, 0.5, 2 / 3, 1.0])
def test_model_scale_validation_accepts_presets(scale):
    runtime.InferenceConfig(model_scale=scale).validate()


def test_despill_and_range_validation():
    with pytest.raises(ValueError):
        runtime.InferenceConfig(despill_color="red").validate()
    with pytest.raises(ValueError):
        runtime.InferenceConfig(despill_method="median").validate()
    with pytest.raises(ValueError):
        runtime.InferenceConfig(start_frame=-5).validate()


def _fg_case(color, method, strength=1.0):
    rgb = np.array([[[.2, .9, .05], [.1, .3, .9]]], np.float32)
    logits = torch.cat((torch.ones(1, 1, 1, 2), cu.linear_to_asinh(
        torch.from_numpy(rgb.transpose(2, 0, 1))[None])), 1)
    meta = {"model_native_hw": (1, 2), "output_hw": (1, 2), "pad": (0, 0, 0, 0),
            "despill_strength": strength, "despill_color": color, "despill_method": method}
    return meta, logits, rgb


def test_default_foreground_matches_legacy_average_wrapper():
    meta, logits, _ = _fg_case("green", "average", 0.5)
    legacy = runtime._despill_average_torch(
        cu.asinh_to_linear(logits[:, 1:4].float()), 0.5)
    np.testing.assert_array_equal(
        runtime._processed_foreground_torch(meta, logits).numpy(), legacy.numpy())
    meta.pop("despill_color")
    meta.pop("despill_method")
    np.testing.assert_array_equal(
        runtime._processed_foreground_torch(meta, logits).numpy(), legacy.numpy())


@pytest.mark.parametrize("method", ["average", "max", "min"])
def test_blue_despill_acts_on_blue_channel(method):
    meta, logits, rgb = _fg_case("blue", method)
    out = runtime._processed_foreground_torch(meta, logits).numpy()[0].transpose(1, 2, 0)
    expected = despill.despill_numpy(rgb, 1.0, "blue", method)
    np.testing.assert_allclose(out, expected, atol=1e-5)
    np.testing.assert_allclose(out[0, 0], rgb[0, 0], atol=1e-5)  # green pixel untouched
    assert out[0, 1, 2] < rgb[0, 1, 2]


def test_auto_color_resolves_from_first_frame(tmp_path):
    for color, rgb in (("green", (40, 200, 40)), ("blue", (40, 40, 200))):
        folder = tmp_path / color
        folder.mkdir()
        cv2.imwrite(str(folder / "f_0001.png"), np.full((16, 16, 3), rgb[::-1], np.uint8))
        meta = probe_frame_dir_meta(str(folder), num_frames=-1, shape_quantum=16, fps=24,
                                    exr_linear=False, model_scale=0.5)
        assert runtime.resolve_despill_color("auto", str(folder), meta, "frame_dir") == color
        assert runtime.resolve_despill_color("blue", str(folder), meta, "frame_dir") == "blue"


def test_premultiply_cutout_encoded_and_float():
    video = np.zeros((1, 1, 2, 4), np.uint16)
    video[..., :3] = (40000, 20000, 65535)
    video[..., 3] = (32768, 0)
    out = runtime._premultiply_cutout(video)
    assert out.dtype == np.uint16
    assert tuple(out[0, 0, 0, :3]) == (
        round(40000 * 32768 / 65535), round(20000 * 32768 / 65535), 32768)
    assert tuple(out[0, 0, 1, :3]) == (0, 0, 0)
    assert (out[..., 3] == video[..., 3]).all() and video[0, 0, 0, 0] == 40000
    exr = np.array([[[[4.0, 2.0, -1.0, 0.25]]]], np.float32)
    np.testing.assert_allclose(runtime._premultiply_cutout(exr)[0, 0, 0], [1.0, .5, -.25, .25])


def test_frame_range_resolution():
    assert resolve_frame_range(10, 3, 4) == (3, 4)
    assert resolve_frame_range(10, 3, -1) == (3, 7)
    assert resolve_frame_range(10, 8, 5) == (8, 2)
    with pytest.raises(ValueError, match="start_frame 10"):
        resolve_frame_range(10, 10, 1)


def test_frame_dir_start_frame_slices_paths(tmp_path):
    for i in range(6):
        cv2.imwrite(str(tmp_path / f"f_{i:04d}.png"), np.full((8, 8, 3), i * 10, np.uint8))
    common = dict(shape_quantum=8, fps=24, exr_linear=False, model_scale=1.0)
    meta = probe_frame_dir_meta(str(tmp_path), num_frames=2, start_frame=3, **common)
    assert meta["start_frame"] == 3 and meta["num_frames"] == 2
    assert [os.path.basename(p) for p in meta["frame_paths"]] == ["f_0003.png", "f_0004.png"]
    meta = probe_frame_dir_meta(str(tmp_path), num_frames=-1, start_frame=4, **common)
    assert meta["num_frames"] == 2
    with pytest.raises(ValueError, match="start_frame"):
        probe_frame_dir_meta(str(tmp_path), num_frames=-1, start_frame=6, **common)


def test_video_start_frame_overrides_start_mode(tmp_path):
    path = str(tmp_path / "v.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (16, 16))
    for i in range(8):
        writer.write(np.full((16, 16, 3), i * 20, np.uint8))
    writer.release()
    common = dict(num_frames=3, shape_quantum=16, native_resolution=True, start_mode="middle",
                  seed=0, model_scale=1.0, linear_brightness=1.0, linear_contrast=1.0,
                  linear_contrast_pivot=0.18)
    assert probe_video_meta(path, **common)["start_frame"] == 2
    meta = probe_video_meta(path, start_frame_override=5, **common)
    assert (meta["start_frame"], meta["num_frames"]) == (5, 3)
    meta = probe_video_meta(path, start_frame_override=6, **{**common, "num_frames": -1})
    assert (meta["start_frame"], meta["num_frames"]) == (6, 2)
    with pytest.raises(ValueError, match="start_frame"):
        probe_video_meta(path, start_frame_override=8, **common)


def test_estimate_render_requirements_is_pure_and_scales():
    full = runtime.estimate_render_requirements(1080, 1920, 100, outputs=("alpha", "fg"))
    half = runtime.estimate_render_requirements(
        1080, 1920, 100, model_scale=0.5, outputs=("alpha", "fg"))
    assert full["model_hw"] == (1152, 1920)
    assert half["model_hw"] == (640, 1024)
    assert half["vram_gb"] < full["vram_gb"]
    low = runtime.estimate_render_requirements(1080, 1920, 100, low_vram=True)
    assert low["vram_gb"] < full["vram_gb"]
    exr = runtime.estimate_render_requirements(
        1080, 1920, 10, outputs=("cutout",), output_format="exr", exr_dtype="half")
    assert exr["disk_bytes"] == int(1080 * 1920 * 4 * 2 * 10 * 0.7)
    flt = runtime.estimate_render_requirements(
        1080, 1920, 10, outputs=("cutout",), output_format="exr", exr_dtype="float")
    assert flt["disk_bytes"] == 2 * exr["disk_bytes"]
    prores = runtime.estimate_render_requirements(
        1080, 1920, 250, outputs=("fg",), output_format="prores", fps=25)
    assert prores["disk_bytes"] == pytest.approx(330e6 / 8 * 10, rel=0.01)
    mp4 = runtime.estimate_render_requirements(1080, 1920, 250, outputs=("fg",), fps=25)
    assert 0 < mp4["disk_bytes"] < prores["disk_bytes"]
    with pytest.raises(ValueError):
        runtime.estimate_render_requirements(1080, 1920, 1, model_scale=2.0)


def test_run_inference_range_premultiply_and_manifest(monkeypatch, tmp_path):
    import test_runtime_publication as pub
    pub._install_fake_pipeline(monkeypatch)
    source = tmp_path / "source"
    source.mkdir()
    for i in range(4):
        cv2.imwrite(str(source / f"frame_{i:04d}.png"), np.full((16, 16, 3), (0, 200, 0), np.uint8))
    cfg = pub._config(tmp_path, outputs=("fg", "cutout"))
    cfg.start_frame = 1
    cfg.num_frames = 2
    cfg.cutout_premultiplied = True
    cfg.despill_method = "max"
    snapshot = pub._run(pub._Model(), source, tmp_path / "out", cfg)
    assert snapshot.entries["cutout"]["start_frame"] == 1
    assert snapshot.entries["cutout"]["alpha_mode"] == "premultiplied"
    assert snapshot.entries["cutout"]["alpha"] == "premultiplied"
    assert snapshot.metadata["despill"]["color"] == "green"
    assert snapshot.metadata["despill"]["requested_color"] == "auto"
    assert snapshot.metadata["despill"]["method"] == "max"
    frames = sorted(snapshot["cutout"].glob("*.exr"))
    assert len(frames) == 2 and frames[0].name.endswith("_000000.exr")
    pixels = cv2.imread(str(frames[0]), cv2.IMREAD_UNCHANGED)
    np.testing.assert_allclose(pixels[..., :3], 0.25, atol=1e-6)  # 0.5 rgb * 0.5 alpha
    np.testing.assert_allclose(pixels[..., 3], 0.5, atol=1e-6)
