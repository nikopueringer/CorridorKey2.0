"""--fit: how a frame is shaped for the network.

native   upstream's behaviour: the frame at its own size, reflect-padded to a multiple of 128 (CK2 only)
square   the frame resized to N x N (N = the size the model was trained at), in linear light, and every output
         resized back to the source size in linear light. GreenFormer only runs this way.

Square-fit frames are read in fp32, decoded to linear exactly as upstream decodes them (video and PNG: sRGB curve;
EXR: display-coded unless --frame_dir_linear), resized, then encoded for each consumer.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from . import encoding as enc

FITS = ("square", "native")


def make_square(meta: dict, size: int) -> dict:
    """Turn a probed (native) meta into a square-fit one: model at size x size, outputs at the source size."""
    meta["model_native_hw"] = (int(size), int(size))
    meta["shape_hw"] = (int(size), int(size))
    meta["pad"] = (0, 0, 0, 0)
    meta["fit"] = "square"
    meta["resize_linear"] = True
    return meta


def _adjust(lin: torch.Tensor, meta: dict) -> torch.Tensor:
    gain = float(meta.get("linear_brightness", 1.0))
    contrast = float(meta.get("linear_contrast", 1.0))
    if abs(gain - 1.0) <= 1e-6 and abs(contrast - 1.0) <= 1e-6:
        return lin
    pivot = float(meta.get("linear_contrast_pivot", 0.18))
    return gain * (pivot + contrast * (lin - pivot))


def square_linear(linear_hwc: np.ndarray, meta: dict) -> torch.Tensor:
    """(H, W, 3) linear fp32 at the source size -> (3, N, N) linear fp32 (brightness / contrast applied)."""
    t = torch.from_numpy(np.ascontiguousarray(linear_hwc.transpose(2, 0, 1)))[None].float()
    return _adjust(enc.resize_linear(t, meta["shape_hw"]), meta)[0]


def square_views(linear_hwc: np.ndarray, meta: dict, need_model: bool = True):
    """Upstream's three reader views (model asinh, foundation sRGB, review sRGB; bf16) for a square-fit frame."""
    lin = square_linear(linear_hwc, meta)
    display = enc.linear_to_srgb(lin.clamp(min=0.0)).clamp(0.0, 1.0).to(torch.bfloat16)
    if not need_model:
        return None, display, display
    return enc.linear_to_asinh(lin).to(torch.bfloat16), display, display


def video_frame_linear(frame_bgr: np.ndarray) -> np.ndarray:
    """A decoded video frame -> linear fp32 RGB, as upstream decodes it (sRGB curve)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return enc.srgb_to_linear(rgb)


def probe_input_hw(input_path: str) -> tuple[int, int]:
    """(height, width) of a video or of the first frame of a frame folder, without decoding the clip."""
    import os
    from corridorkey.video_io import frame_paths
    if os.path.isdir(input_path):
        paths = frame_paths(input_path)
        if not paths:
            raise ValueError(f"--input {input_path}: no frames found")
        im = cv2.imread(paths[0], cv2.IMREAD_UNCHANGED)
        if im is None:
            raise ValueError(f"--input {input_path}: cannot read {paths[0]}")
        return int(im.shape[0]), int(im.shape[1])
    if not os.path.isfile(input_path):
        raise ValueError(f"--input {input_path}: not found")
    cap = cv2.VideoCapture(input_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"--input {input_path}: cannot open the video")
        h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    finally:
        cap.release()
    if h <= 0 or w <= 0:
        raise ValueError(f"--input {input_path}: the video reports no frame size")
    return h, w


def sample_frames_22(input_path: str, meta: dict, n: int = 7, max_side: int = 640) -> list:
    """n frames spread evenly over the frames to be processed (first and last included), as small 2.2-gamma RGB
    images (the encoding the key works in), for --screen auto."""
    import os
    from corridorkey.video_io import _read_frame_dir_views
    total = int(meta["num_frames"])
    idx = sorted({int(round(i * (total - 1) / max(n - 1, 1))) for i in range(n)}) if total > 1 else [0]
    out = []

    def small(lin):
        h, w = lin.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            lin = cv2.resize(lin, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        return np.clip(np.clip(lin, 0, None) ** (1 / enc.GF_GAMMA), 0, 1).astype(np.float32)
    if os.path.isdir(input_path):
        for i in idx:
            _d, lin = _read_frame_dir_views(meta["frame_paths"][i], exr_linear=bool(meta.get("exr_linear", False)))
            out.append(small(np.asarray(lin, np.float32)))
        return out
    cap = cv2.VideoCapture(input_path)
    try:
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta["start_frame"]) + i)
            ok, frame = cap.read()
            if ok:
                out.append(small(video_frame_linear(frame)))
    finally:
        cap.release()
    if not out:
        raise RuntimeError(f"{input_path}: could not read any frame to detect the screen colour")
    return out


def iter_linear_frames(input_path: str, meta: dict):
    """(t, (H, W, 3) linear fp32 at the source size) for every frame of a video or frame folder (GreenFormer)."""
    import os
    from corridorkey.video_io import _read_frame_dir_views
    if os.path.isdir(input_path):
        for t, p in enumerate(meta["frame_paths"]):
            _display, linear = _read_frame_dir_views(p, exr_linear=bool(meta.get("exr_linear", False)))
            yield t, np.asarray(linear, np.float32)
        return
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    try:
        if int(meta["start_frame"]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta["start_frame"]))
        for t in range(int(meta["num_frames"])):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"{input_path}: failed decoding frame {int(meta['start_frame']) + t}")
            yield t, video_frame_linear(frame)
    finally:
        cap.release()
