"""FG/Cutout parity across HDR, despill, mapping and transfer encodings."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch

from corridorkey import color_utils as cu
from corridorkey import runtime


def fixture(strength=.5, linear_video=False):
    rgb = np.array([[[.1, .9, .2], [-.2, 4., .3], [2., 2., 2.]]], np.float32)
    alpha = np.array([[0., .1, 1.]], np.float32)
    logits = torch.cat((torch.from_numpy(alpha)[None],
                        cu.linear_to_asinh(torch.from_numpy(rgb.transpose(2, 0, 1)))), 0)[None]
    meta = {"model_native_hw": (1, 3), "output_hw": (1, 3), "pad": (0, 0, 0, 0),
            "despill_strength": strength, "cutout_linear": linear_video}
    checker = torch.full((3, 1, 3), .5)
    return meta, logits, checker, rgb, alpha


@pytest.mark.parametrize("strength", [0., .5, 1.])
def test_hdr_foreground_cutout_and_checker_share_despilled_rgb(strength):
    meta, logits, checker, rgb, alpha = fixture(strength)
    result = runtime._render_predictions_exr_torch(meta, {"fg", "cutout", "alpha", "checker"}, checker, logits)
    # Independent channel equation; negative/HDR input, zero/partial/full alpha.
    spill = np.maximum(rgb[..., 1] - (rgb[..., 0] + rgb[..., 2]) / 2, 0) * strength
    expected = rgb + np.stack((spill / 2, -spill, spill / 2), -1)
    np.testing.assert_allclose(result["fg"][0, ..., ::-1], expected, atol=2e-6)
    np.testing.assert_array_equal(result["fg"], result["cutout"][..., :3])
    np.testing.assert_array_equal(result["cutout"][0, ..., 3], alpha)
    np.testing.assert_array_equal(result["alpha"][0, ..., 0], alpha)
    background = float(cu.srgb_to_linear(np.array(.5, np.float32)))
    np.testing.assert_allclose(result["checker"][0, ..., ::-1],
                               expected * alpha[..., None] + background * (1 - alpha[..., None]), atol=2e-6)
    assert result["fg"].max() > 1  # No display clipping in EXR.
    only_fg = runtime._render_predictions_exr_torch(meta, {"fg"}, checker, logits)
    np.testing.assert_array_equal(only_fg["fg"], result["fg"])


@pytest.mark.parametrize("linear_video", [False, True])
@pytest.mark.parametrize("strength", [0., .5, 1.])
def test_video_uses_same_foreground_as_exr_before_encoding(strength, linear_video):
    meta, logits, checker, _, _ = fixture(strength, linear_video)
    outputs = {"fg", "cutout", "alpha", "checker"}
    floating = runtime._render_predictions_exr_torch(meta, outputs, checker, logits)
    video = runtime._render_predictions_torch(meta, outputs, checker, logits)
    np.testing.assert_array_equal(video["fg"], video["cutout"][..., :3])
    for name in ("fg", "cutout", "alpha"):
        expected = runtime._float_output_to_video(floating[name], name, cutout_linear=linear_video)
        np.testing.assert_allclose(video[name], expected, atol=1)
    # Checker must preview the video's representable foreground, not composite
    # an HDR value before clipping and show a different translucent edge.
    alpha = floating["cutout"][..., 3:4]
    composite = (np.clip(floating["fg"], 0, 1) * alpha
                 + float(cu.srgb_to_linear(np.array(.5, np.float32))) * (1-alpha))
    expected = runtime._float_output_to_video(composite, "checker")
    np.testing.assert_allclose(video["checker"], expected, atol=1)


def test_mapping_preserves_fg_cutout_parity_without_changing_matte():
    meta, logits, checker, _, _ = fixture()
    result = runtime._render_predictions_exr_torch(meta, {"fg", "cutout", "checker"}, checker, logits)
    alpha = result["cutout"][..., 3].copy()
    runtime._map_rendered_working(result, "opendrt_base", {"fg", "cutout", "checker"}, checker)
    np.testing.assert_array_equal(result["fg"], result["cutout"][..., :3])
    np.testing.assert_array_equal(result["cutout"][..., 3], alpha)


def test_foreground_only_gui_exposes_despill_and_shared_video_encoding(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    import gui.settings_panel as panel_module
    from gui.command import JobSettings, infer_args
    from gui.clips import Clip
    app = QApplication.instance() or QApplication([])
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(panel_module, "QSettings", lambda: store)
    panel = panel_module.SettingsPanel()
    try:
        panel.load(JobSettings(outputs=["fg"], output_format="video"))
        assert panel.despill.isEnabled()
        assert panel.cutout_colour.isEnabled()
        panel.cutout_colour.setCurrentIndex(panel.cutout_colour.findData("linear"))
        clip = Clip(tmp_path / "source.mov", tmp_path / "source.mov", False)
        args = infer_args(clip, panel.settings(), tmp_path / "out")
        assert "--video_rgb_linear" in args
        panel.color_output.setCurrentIndex(panel.color_output.findData("source_rgb"))
        assert not panel.despill.isEnabled()
        assert not panel.cutout_colour.isEnabled()
    finally:
        panel.close()
        app.processEvents()


def test_linear_video_previews_preserve_shadows_before_display_encoding(tmp_path):
    import shutil
    import subprocess
    from gui.frames import FrameSource
    if not shutil.which('ffmpeg'):
        pytest.skip('FFmpeg required')
    rgba = np.ones((2, 3, 4), dtype='<u2') * 65535
    rgba[..., :3] = np.array([65, 196, 393], dtype='<u2')[None, :, None]
    # Preserve the shadow codes while avoiding FFmpeg 4.4's tiny FFV1 slices.
    rgba = np.tile(rgba, (8, 8, 1))
    path = tmp_path / 'linear.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba64le', '-s:v', '24x16',
                    '-r', '24', '-i', 'pipe:0', '-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'gbrap16le', str(path)],
                   input=rgba.tobytes(), check=True)
    frames = []
    for cutout in (False, True):
        source = FrameSource(path, profile_id='linear_rec709', cutout=cutout,
                             manifest_entry={'frame_count': 1, 'native_fps': 24})
        try:
            frames.append(source.read(0))
        finally:
            source.close()
    expected = (cu.linear_to_srgb(rgba[..., :3].astype(np.float32) / 65535) * 255 + .5).astype(np.uint8)
    for frame in frames:
        np.testing.assert_allclose(frame, expected, atol=1)
    np.testing.assert_array_equal(frames[0], frames[1])
