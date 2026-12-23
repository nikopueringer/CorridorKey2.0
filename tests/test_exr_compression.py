import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from corridorkey.video_io import ExrSequenceWriter


class ExrCompressionTests(unittest.TestCase):
    def test_round_trip(self):
        frame = np.linspace(-1, 4, 64 * 64 * 4, dtype=np.float32).reshape(64, 64, 4)
        # OpenEXR stores the compression attribute as a single byte.
        attribute = b"compression\0compression\0\x01\x00\x00\x00"
        for dtype in ("half", "float"):
            expected = frame.astype(np.float16).astype(np.float32) if dtype == "half" else frame
            for mode, code in ((None, 3), ("zip", 3), ("piz", 4), ("none", 0)):
                with self.subTest(dtype=dtype, mode=mode), tempfile.TemporaryDirectory() as tmp:
                    options = {} if mode is None else {"compression": mode}
                    writer = ExrSequenceWriter(tmp, 24, (64, 64), channels=4,
                                               dtype=dtype, **options)
                    writer.write(frame)
                    writer.release()
                    path = Path(tmp) / "frame_000000.exr"
                    self.assertIn(attribute + bytes([code]), path.read_bytes())
                    actual = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                    np.testing.assert_array_equal(actual, expected)

    def test_invalid_compression(self):
        with self.assertRaisesRegex(ValueError, "compression"):
            ExrSequenceWriter(".", 24, (64, 64), compression="invalid")
