import unittest

import numpy as np
import torch

from corridorkey.runtime import (
    _render_predictions_exr_torch,
    _render_predictions_torch,
    _resize_output_torch,
)
from corridorkey.video_io import resize_chw_lanczos


class ModelScaleTests(unittest.TestCase):
    def test_native_size_skips_resampling(self):
        frames = torch.zeros(2, 3, 8, 8)
        meta = dict(model_native_hw=(8, 8), output_hw=(8, 8))
        self.assertIs(_resize_output_torch(frames, meta), frames)

    def test_scaled_render_restores_source_dimensions_after_crop(self):
        logits = torch.zeros(2, 4, 8, 8)
        logits[0, 0, 2:5, 1:6] = torch.arange(5) / 4
        logits[1, 0, 2:5, 1:6] = 0.5
        for size in ((7, 11), (2, 3)):
            with self.subTest(output_hw=size):
                meta = dict(model_native_hw=(3, 5), output_hw=size, pad=(1, 2, 2, 3))
                outputs = {"alpha", "cutout", "fg", "checker"}
                checker = torch.zeros(3, *size)
                exr = _render_predictions_exr_torch(meta, outputs, checker, logits)
                video = _render_predictions_torch(meta, outputs, checker, logits)
                for rendered in (exr, video):
                    for name in outputs:
                        self.assertEqual(rendered[name].shape[:3], (2, *size))
                expected = resize_chw_lanczos(logits[0, :1, 2:5, 1:6].numpy(), size)
                np.testing.assert_allclose(exr["alpha"][0, ..., 0], expected[0].clip(0, 1))
                np.testing.assert_allclose(exr["alpha"][1], 0.5, atol=1e-6)
                np.testing.assert_array_equal(exr["cutout"][..., 3:], exr["alpha"])
