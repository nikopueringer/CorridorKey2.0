from __future__ import annotations

import functools
import glob
import math
import os
import queue
import re
import shutil
import subprocess
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import torch

from . import color_utils as cu
from .camera_video import CameraVideoReader, read_frame_dir_codes
from .media_probe import positive_fps, probe_video


@dataclass
class WriterConfig:
    ffmpeg_bin: str = "ffmpeg"
    codec: str = "libx264"
    crf: int = 12
    preset: str = "medium"
    pix_fmt: str = "yuv444p10le"
    bitrate: str | None = None
    threads: int = 2
    keep_takes: int = 0  # previous renders kept as takes (0 = replace)


class _QueuedWriter:
    """Queue helpers shared by asynchronous video and EXR writers."""

    def _init_queue(self, maxsize: int):
        if int(maxsize) < 1:
            raise ValueError(f"writer queue maxsize must be >= 1, got {maxsize}")
        self.q = queue.Queue(maxsize=int(maxsize))
        self.err: Exception | None = None
        self._submit_lock = threading.Lock()
        self._err_lock = threading.Lock()
        self._release_lock = threading.Lock()
        self._closing = False
        self._released = False

    def _record_error(self, exc: Exception):
        with self._err_lock:
            if self.err is None:
                self.err = exc

    def _enqueue(self, item, *, internal: bool = False):
        # A late parallel EXR failure can leave the dispatcher asleep in get().
        # Its shutdown sentinel must still be delivered after recording an error.
        while True:
            if self.err is not None and not internal:
                raise self.err
            if self._closing and not internal:
                raise RuntimeError("writer is closing")
            if not self.thread.is_alive():
                if self.err is not None:
                    raise self.err
                raise RuntimeError("writer worker stopped before accepting queued data")
            try:
                self.q.put(item, timeout=0.05)
                # A worker may fail and free a queue slot between our poll and
                # this put. Do not report success for an item accepted only
                # because a failed worker began draining its pending queue.
                if self.err is not None and not internal:
                    self._drain_pending()
                    raise self.err
                if self._closing and not internal:
                    self._drain_pending()
                    raise RuntimeError("writer is closing")
                if not internal and not self.thread.is_alive():
                    if self.err is not None:
                        self._drain_pending()
                        raise self.err
                    self._drain_pending()
                    raise RuntimeError("writer worker stopped while accepting queued data")
                return
            except queue.Full:
                # Recheck worker state on every timeout. In particular, never
                # strand a producer behind a full queue after worker failure.
                continue

    def _drain_pending(self):
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return
            else:
                self.q.task_done()


def require_ffmpeg(ffmpeg_bin: str) -> None:
    if shutil.which(ffmpeg_bin) is None:
        raise FileNotFoundError(
            f"ffmpeg binary not found: {ffmpeg_bin}. "
            "Install ffmpeg or pass --ffmpeg_bin.")


def safe_remove(path: str | os.PathLike | None) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def none_path(path: str | None) -> str | None:
    if path is None:
        return None
    text = str(path).strip()
    if text.lower() in ("", "none", "null", "off", "false", "-"):
        return None
    return str(path)


def raw_clip_name(path: str | os.PathLike) -> str:
    norm = os.path.normpath(str(path))
    name = os.path.splitext(os.path.basename(norm))[0]
    if name.lower() in {"input", "frames", "rgb"}:
        return os.path.basename(os.path.dirname(norm)) or name
    return name


_FRAME_EXTS = (".exr", ".png", ".jpg", ".jpeg")


def _natural_key(path: str):
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def frame_paths(frame_dir: str | os.PathLike) -> list[str]:
    """Image frames in ``frame_dir``, in natural (numeric-aware) order.

    Extensions are matched case-insensitively (``.PNG``/``.EXR`` too) and
    unpadded numbering (``f_2`` before ``f_10``) keeps temporal order.
    """
    frame_dir = str(frame_dir)
    paths = [os.path.join(frame_dir, n) for n in os.listdir(frame_dir)
             if n.lower().endswith(_FRAME_EXTS)
             and os.path.isfile(os.path.join(frame_dir, n))]
    return sorted(paths, key=_natural_key)


def ceil_to_multiple(x: int, q: int) -> int:
    return max(q, ((int(x) + q - 1) // q) * q)


def scaled_hw(h: int, w: int, scale: float) -> tuple[int, int]:
    scale = float(scale)
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    return max(1, int(round(h * scale))), max(1, int(round(w * scale)))


def resize_hwc_lanczos(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    if img.shape[:2] == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LANCZOS4)


def resize_chw_lanczos(x: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    if x.shape[-2:] == (h, w):
        return x
    if x.shape[0] == 1:
        y = cv2.resize(x[0], (w, h), interpolation=cv2.INTER_LANCZOS4)
        return y[None].astype(x.dtype, copy=False)
    y = cv2.resize(np.moveaxis(x, 0, -1), (w, h),
                   interpolation=cv2.INTER_LANCZOS4)
    return np.moveaxis(y, -1, 0).astype(x.dtype, copy=False)


def center_pad_to_shape(img: np.ndarray, h_out: int, w_out: int):
    h, w = img.shape[:2]
    pad_t = (h_out - h) // 2
    pad_b = h_out - h - pad_t
    pad_l = (w_out - w) // 2
    pad_r = w_out - w - pad_l
    if pad_t or pad_b or pad_l or pad_r:
        img = cv2.copyMakeBorder(
            img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
    return img, (pad_l, pad_r, pad_t, pad_b)


def crop_chw_to_native(x: np.ndarray, native_hw: tuple[int, int], pad):
    h, w = native_hw
    pad_l, _, pad_t, _ = pad
    return x[..., pad_t:pad_t + h, pad_l:pad_l + w]


def crop_model_chw_to_output(x: np.ndarray, model_native_hw, pad, output_hw):
    cropped = crop_chw_to_native(x, model_native_hw, pad)
    return resize_chw_lanczos(cropped, output_hw)


def read_image_rgb(path: str | os.PathLike):
    path = str(path)
    if path.lower().endswith(".exr"):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(path)
        img = img.astype(np.float32, copy=False)
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def read_hint_image(path: str | os.PathLike) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        img = img.astype(np.float32)
    if img.ndim == 3:
        img = img[:, :, 3] if img.shape[2] == 4 else img[:, :, 0]
    return np.clip(img, 0.0, 1.0)


def has_linear_adjust(meta: dict) -> bool:
    return (
        abs(float(meta.get("linear_brightness", 1.0)) - 1.0) > 1e-6
        or abs(float(meta.get("linear_contrast", 1.0)) - 1.0) > 1e-6
    )


def apply_linear_adjust(linear: np.ndarray, meta: dict) -> np.ndarray:
    gain = float(meta.get("linear_brightness", 1.0))
    contrast = float(meta.get("linear_contrast", 1.0))
    if abs(gain - 1.0) <= 1e-6 and abs(contrast - 1.0) <= 1e-6:
        return linear
    pivot = float(meta.get("linear_contrast_pivot", 0.18))
    return gain * (pivot + contrast * (linear - pivot))


def invert_linear_adjust(linear: np.ndarray, meta: dict) -> np.ndarray:
    gain = float(meta.get("linear_brightness", 1.0))
    contrast = float(meta.get("linear_contrast", 1.0))
    if abs(gain - 1.0) <= 1e-6 and abs(contrast - 1.0) <= 1e-6:
        return linear
    pivot = float(meta.get("linear_contrast_pivot", 0.18))
    return (linear / gain - pivot) / contrast + pivot


def resolve_frame_range(total: int, start_frame: int, num_frames: int, *,
                        what: str = "clip") -> tuple[int, int]:
    """Explicit [start, start+num) range as (start, count); num<=0 runs to the end."""
    start_frame = int(start_frame)
    if start_frame < 0:
        raise ValueError(f"start_frame must be >= 0, got {start_frame}")
    if total > 0 and start_frame >= total:
        raise ValueError(
            f"start_frame {start_frame} is outside the {what} "
            f"(it has {total} frames, valid range 0-{total - 1})")
    remaining = total - start_frame
    count = remaining if num_frames <= 0 else min(int(num_frames), remaining)
    return start_frame, count


def probe_video_meta(video_path: str, *, num_frames: int, shape_quantum: int,
                     native_resolution: bool, start_mode: str, seed: int,
                     model_scale: float, linear_brightness: float,
                     linear_contrast: float,
                     linear_contrast_pivot: float,
                     decoded_frame_count: int | None = None,
                     start_frame_override: int = -1) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    native_fps = positive_fps(cap.get(cv2.CAP_PROP_FPS))
    w_native = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_native = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if native_fps is None:
        native_fps = positive_fps(probe_video(video_path).fps) or 24.0
    if decoded_frame_count is not None:
        if decoded_frame_count <= 0:
            raise ValueError("decoded frame count must be positive")
        if n_total != decoded_frame_count:
            print(f"  Frame count corrected: container reports {n_total}, "
                  f"decoder outputs {decoded_frame_count}")
        n_total = int(decoded_frame_count)

    q = int(shape_quantum)
    if native_resolution:
        h_model, w_model = scaled_hw(h_native, w_native, model_scale)
        h_out = ceil_to_multiple(h_model, q)
        w_out = ceil_to_multiple(w_model, q)
        pad_l = (w_out - w_model) // 2
        pad_r = w_out - w_model - pad_l
        pad_t = (h_out - h_model) // 2
        pad_b = h_out - h_model - pad_t
        output_hw = (h_native, w_native)
        native_hw = (h_native, w_native)
    else:
        raise ValueError("non-native inference is intentionally not exposed")

    start_frame = 0
    if start_frame_override >= 0:
        start_frame, n_to_load = resolve_frame_range(
            n_total, start_frame_override, num_frames, what="video")
    else:
        n_to_load = n_total if num_frames <= 0 else min(num_frames, n_total)
        max_start = max(n_total - n_to_load, 0)
        if max_start > 0 and num_frames > 0:
            if start_mode == "middle":
                start_frame = max_start // 2
            elif start_mode == "random_middle":
                lo = max_start // 4
                hi = (3 * max_start) // 4
                start_frame = int(np.random.default_rng(int(seed)).integers(lo, hi + 1))
            elif start_mode != "begin":
                raise ValueError(f"unknown start mode {start_mode!r}")

    meta = {
        "total_frames": n_total if n_total > 0 else None,
        "native_fps": native_fps,
        "native_hw": native_hw,
        "output_hw": output_hw,
        "model_native_hw": (h_model, w_model),
        "model_scale": float(model_scale),
        "source_hw": (h_native, w_native),
        "shape_hw": (h_out, w_out),
        "start_frame": start_frame,
        "num_frames": n_to_load,
        "pad": (pad_l, pad_r, pad_t, pad_b),
        "native_resolution": True,
        "linear_brightness": float(linear_brightness),
        "linear_contrast": float(linear_contrast),
        "linear_contrast_pivot": float(linear_contrast_pivot),
    }
    print(f"  probed {n_to_load} frames @ {w_out}x{h_out} "
          f"(native {w_native}x{h_native}, fps {native_fps:.2f}, "
          f"start={start_frame}, pad={meta['pad']})")
    return meta


def _read_frame_dir_views(path: str, *, exr_linear: bool):
    raw = read_image_rgb(path)
    if exr_linear:
        linear = raw.astype(np.float32, copy=False)
        display = np.clip(cu.linear_to_srgb(np.maximum(linear, 0.0)), 0.0, 1.0)
    else:
        display = np.clip(raw.astype(np.float32, copy=False), 0.0, 1.0)
        linear = cu.srgb_to_linear(display)
    return display, linear


def probe_frame_dir_meta(frame_dir: str, *, num_frames: int,
                         shape_quantum: int, fps: float,
                         exr_linear: bool, model_scale: float,
                         start_frame: int = -1) -> dict:
    paths = frame_paths(frame_dir)
    if not paths:
        raise RuntimeError(f"No frames found under {frame_dir}")
    first_index = 0
    if start_frame >= 0:
        first_index, count = resolve_frame_range(
            len(paths), start_frame, num_frames, what="frame folder")
        paths = paths[first_index:first_index + count]
    elif num_frames > 0:
        paths = paths[:num_frames]
    first_display, _ = _read_frame_dir_views(paths[0], exr_linear=exr_linear)
    h_native, w_native = first_display.shape[:2]
    h_model, w_model = scaled_hw(h_native, w_native, model_scale)
    h_out = ceil_to_multiple(h_model, shape_quantum)
    w_out = ceil_to_multiple(w_model, shape_quantum)
    pad_l = (w_out - w_model) // 2
    pad_r = w_out - w_model - pad_l
    pad_t = (h_out - h_model) // 2
    pad_b = h_out - h_model - pad_t
    meta = {
        "frame_paths": paths,
        "native_fps": float(fps),
        "native_hw": (h_native, w_native),
        "output_hw": (h_native, w_native),
        "model_native_hw": (h_model, w_model),
        "model_scale": float(model_scale),
        "source_hw": (h_native, w_native),
        "shape_hw": (h_out, w_out),
        # frame_paths is already sliced to the selected range; start_frame is
        # the absolute index of its first entry (hint folders are offset by it).
        "start_frame": first_index,
        "num_frames": len(paths),
        "pad": (pad_l, pad_r, pad_t, pad_b),
        "native_resolution": True,
        "exr_linear": bool(exr_linear),
        "linear_brightness": 1.0,
        "linear_contrast": 1.0,
        "linear_contrast_pivot": 0.18,
    }
    print(f"  probed {len(paths)} frames from {frame_dir} @ {w_out}x{h_out} "
          f"(native {w_native}x{h_native}, fps {fps:.2f}, "
          f"exr_linear={exr_linear}, pad={meta['pad']})")
    return meta


@functools.lru_cache(maxsize=8)
def _uint8_view_luts(gain: float, contrast: float, pivot: float):
    """bfloat16 bit patterns of each preprocessed view for all 256 code values.

    Without a resize every view is a pure per-pixel function of the 8-bit code
    value, so the float sRGB decode and asinh encode only need to run 256 times
    instead of once per pixel. The tables are built by the same functions as
    the float path, so the resulting tensors are identical.
    """
    meta = {"linear_brightness": gain, "linear_contrast": contrast,
            "linear_contrast_pivot": pivot}
    # Repeat each code so it is evaluated by the same vectorized kernels as a
    # full frame rather than by a scalar tail loop.
    rep = 64
    frame = np.repeat(np.arange(256, dtype=np.uint8), rep).astype(np.float32) / 255.0
    linear_model = apply_linear_adjust(cu.srgb_to_linear(frame), meta)

    def bits(x: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(x[::rep]))
        return t.to(dtype=torch.bfloat16).view(torch.int16).numpy()

    review = bits(frame)
    foundation = (bits(cu.linear_to_vfm_sdr(linear_model))
                  if has_linear_adjust(meta) else review)
    return bits(cu.linear_to_asinh(linear_model)), foundation, review


def _lut_to_bf16(chw_u8: np.ndarray, lut_bits: np.ndarray) -> torch.Tensor:
    out = cv2.LUT(chw_u8.reshape(-1, chw_u8.shape[-1]), lut_bits)
    return torch.from_numpy(out.reshape(chw_u8.shape)).view(torch.bfloat16)


def _preprocess_uint8_bgr_views(frame_bgr: np.ndarray, meta: dict, *,
                                need_model: bool):
    """Table-lookup equivalent of the float path for unscaled 8-bit frames."""
    h_out, w_out = meta["shape_hw"]
    # Reflect padding copies pixels, so it commutes with the per-pixel lookup.
    padded, _ = center_pad_to_shape(frame_bgr, h_out, w_out)
    chw = np.ascontiguousarray(padded.transpose(2, 0, 1)[::-1])
    model_lut, foundation_lut, review_lut = _uint8_view_luts(
        float(meta.get("linear_brightness", 1.0)),
        float(meta.get("linear_contrast", 1.0)),
        float(meta.get("linear_contrast_pivot", 0.18)))
    review = _lut_to_bf16(chw, review_lut)
    foundation = (review if foundation_lut is review_lut
                  else _lut_to_bf16(chw, foundation_lut))
    model = _lut_to_bf16(chw, model_lut) if need_model else None
    return model, foundation, review


def _is_unscaled_uint8_bgr(frame, meta: dict) -> bool:
    return (frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3
            and frame.shape[:2] == tuple(meta["model_native_hw"]))


def preprocess_video_frame_views(frame_bgr, meta: dict, *, need_model: bool):
    h_out, w_out = meta["shape_hw"]
    h_model, w_model = meta["model_native_hw"]
    if _is_unscaled_uint8_bgr(frame_bgr, meta):
        return _preprocess_uint8_bgr_views(frame_bgr, meta, need_model=need_model)
    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    frame = resize_hwc_lanczos(frame, (h_model, w_model))
    frame, _ = center_pad_to_shape(frame, h_out, w_out)
    review = torch.from_numpy(frame.transpose(2, 0, 1)).to(dtype=torch.bfloat16)
    if not need_model and not has_linear_adjust(meta):
        return None, review, review
    linear = cu.srgb_to_linear(frame)
    linear_model = apply_linear_adjust(linear, meta)
    if has_linear_adjust(meta):
        foundation_np = cu.linear_to_vfm_sdr(linear_model)
        foundation = torch.from_numpy(
            foundation_np.transpose(2, 0, 1)).to(dtype=torch.bfloat16)
    else:
        foundation = review
    if not need_model:
        return None, foundation, review
    model = cu.linear_to_asinh(linear_model)
    model_t = torch.from_numpy(model.transpose(2, 0, 1)).to(dtype=torch.bfloat16)
    return model_t, foundation, review


def preprocess_camera_code_views(rgb_codes: np.ndarray, meta: dict, *,
                                 need_model: bool):
    """Decode camera RGB codes to working-linear before spatial resampling."""
    from .camera_color import decode_to_working

    linear = decode_to_working(rgb_codes, str(meta["input_color_space"]))
    linear = apply_linear_adjust(linear, meta)
    h_out, w_out = meta["shape_hw"]
    h_model, w_model = meta["model_native_hw"]
    linear = resize_hwc_lanczos(linear, (h_model, w_model))
    linear, _ = center_pad_to_shape(linear, h_out, w_out)
    review_np = np.clip(cu.linear_to_srgb(np.maximum(linear, 0.0)), 0.0, 1.0)
    review = torch.from_numpy(review_np.transpose(2, 0, 1)).to(dtype=torch.bfloat16)
    foundation_np = cu.linear_to_vfm_sdr(linear)
    foundation = torch.from_numpy(
        foundation_np.transpose(2, 0, 1)).to(dtype=torch.bfloat16)
    if not need_model:
        return None, foundation, review
    model_np = cu.linear_to_asinh(linear)
    model = torch.from_numpy(model_np.transpose(2, 0, 1)).to(dtype=torch.bfloat16)
    return model, foundation, review


def preprocess_frame_dir_path(path: str, meta: dict, *, need_model: bool):
    h_out, w_out = meta["shape_hw"]
    h_model, w_model = meta["model_native_hw"]
    if (not meta.get("exr_linear", False)
            and not str(path).lower().endswith(".exr")
            and not has_linear_adjust(meta)):
        # The original frame-directory float path does not apply these adjustments.
        # Keep adjusted metadata on that path to preserve its existing behavior.
        frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise FileNotFoundError(path)
        if _is_unscaled_uint8_bgr(frame_bgr, meta):
            return _preprocess_uint8_bgr_views(
                frame_bgr, meta, need_model=need_model)
    display, linear = _read_frame_dir_views(
        path, exr_linear=bool(meta.get("exr_linear", False)))
    display = resize_hwc_lanczos(display, (h_model, w_model))
    linear = resize_hwc_lanczos(linear, (h_model, w_model))
    display, _ = center_pad_to_shape(np.clip(display, 0.0, 1.0), h_out, w_out)
    display_t = torch.from_numpy(
        display.transpose(2, 0, 1)).to(dtype=torch.bfloat16)
    if not need_model:
        return None, display_t, display_t
    linear, _ = center_pad_to_shape(linear, h_out, w_out)
    model = cu.linear_to_asinh(linear)
    model_t = torch.from_numpy(model.transpose(2, 0, 1)).to(dtype=torch.bfloat16)
    return model_t, display_t, display_t


class SequentialVideoWindowReader:
    def __init__(self, video_path: str, meta: dict):
        self.video_path = video_path
        self.meta = meta
        self.start_frame = int(meta["start_frame"])
        self.n_frames = int(meta["num_frames"])
        self.camera_reader = None
        if meta.get("input_color_space", "legacy") != "legacy":
            h, w = meta["native_hw"]
            self.camera_reader = CameraVideoReader(
                video_path, width=w, height=h,
                input_range=meta.get("input_range", "auto"),
                ffmpeg_bin=meta.get("ffmpeg_bin", "ffmpeg"),
                total_frames=meta.get("total_frames"))
            self.cap = None
        else:
            self.cap = cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open video: {video_path}")
            if self.start_frame:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        self.next_t = 0
        self.cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def close(self):
        if self.camera_reader is not None:
            self.camera_reader.close()
        if self.cap is not None:
            self.cap.release()

    def _read_until(self, t_end: int):
        while self.next_t < t_end:
            if self.camera_reader is not None:
                codes = self.camera_reader.read_code_frame(self.start_frame + self.next_t)
                views = preprocess_camera_code_views(codes, self.meta, need_model=True)
            else:
                ret, frame = self.cap.read()
                if not ret:
                    raise RuntimeError(
                        f"{self.video_path}: failed decoding frame "
                        f"{self.start_frame + self.next_t}")
                views = preprocess_video_frame_views(frame, self.meta, need_model=True)
            self.cache[self.next_t] = views
            self.next_t += 1

    def skip_to(self, t: int):
        """Jump forward to window-relative frame t without preprocessing."""
        if t <= self.next_t:
            return
        if self.camera_reader is not None:
            self.camera_reader.read_code_frame(self.start_frame + t - 1)
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame + t)
        self.cache.clear()
        self.next_t = t

    def window(self, t0: int, t1: int):
        self._read_until(t1)
        model = torch.stack([self.cache[t][0] for t in range(t0, t1)])
        foundation = torch.stack([self.cache[t][1] for t in range(t0, t1)])
        review = torch.stack([self.cache[t][2] for t in range(t0, t1)])
        for old_t in [k for k in self.cache if k < t0]:
            del self.cache[old_t]
        return model, foundation, review


class SequentialFrameDirWindowReader:
    def __init__(self, frame_dir: str, meta: dict):
        self.frame_dir = frame_dir
        self.meta = meta
        self.paths = meta["frame_paths"]
        self.next_t = 0
        self.cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def close(self):
        pass

    def _read_until(self, t_end: int):
        while self.next_t < t_end:
            if self.meta.get("input_color_space", "legacy") != "legacy":
                codes = read_frame_dir_codes(self.paths[self.next_t])
                views = preprocess_camera_code_views(codes, self.meta, need_model=True)
            else:
                views = preprocess_frame_dir_path(
                    self.paths[self.next_t], self.meta, need_model=True)
            self.cache[self.next_t] = views
            self.next_t += 1

    def skip_to(self, t: int):
        if t > self.next_t:
            self.cache.clear()
            self.next_t = t

    def window(self, t0: int, t1: int):
        self._read_until(t1)
        model = torch.stack([self.cache[t][0] for t in range(t0, t1)])
        foundation = torch.stack([self.cache[t][1] for t in range(t0, t1)])
        review = torch.stack([self.cache[t][2] for t in range(t0, t1)])
        for old_t in [k for k in self.cache if k < t0]:
            del self.cache[old_t]
        return model, foundation, review


def iter_video_frame_chunks(video_path: str, meta: dict, *, chunk_size: int,
                            need_model: bool, view: str = "foundation"):
    if view not in ("foundation", "review"):
        raise ValueError(f"unsupported frame view {view!r}")
    if meta.get("input_color_space", "legacy") != "legacy":
        h, w = meta["native_hw"]
        reader = CameraVideoReader(video_path, width=w, height=h,
                                   input_range=meta.get("input_range", "auto"),
                                   ffmpeg_bin=meta.get("ffmpeg_bin", "ffmpeg"),
                                   total_frames=meta.get("total_frames"))
        t = 0
        try:
            while t < int(meta["num_frames"]):
                model_list = [] if need_model else None
                foundation_list = []
                t0 = t
                while t < int(meta["num_frames"]) and len(foundation_list) < chunk_size:
                    codes = reader.read_code_frame(int(meta["start_frame"]) + t)
                    model, foundation, review = preprocess_camera_code_views(
                        codes, meta, need_model=need_model)
                    if need_model:
                        model_list.append(model)
                    foundation_list.append(review if view == "review" else foundation)
                    t += 1
                if not foundation_list:
                    break
                yield t0, (torch.stack(model_list) if need_model else None), torch.stack(foundation_list)
        finally:
            reader.close()
        if t < int(meta["num_frames"]):
            raise RuntimeError(
                f"{video_path}: decoded only {t}/{meta['num_frames']} requested frames")
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    if int(meta["start_frame"]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta["start_frame"]))
    t = 0
    try:
        while t < int(meta["num_frames"]):
            model_list = [] if need_model else None
            foundation_list = []
            t0 = t
            while t < int(meta["num_frames"]) and len(foundation_list) < chunk_size:
                ret, frame = cap.read()
                if not ret:
                    break
                model, foundation, review = preprocess_video_frame_views(
                    frame, meta, need_model=need_model)
                if need_model:
                    model_list.append(model)
                foundation_list.append(review if view == "review" else foundation)
                t += 1
            if not foundation_list:
                break
            yield t0, (torch.stack(model_list) if need_model else None), torch.stack(foundation_list)
    finally:
        cap.release()
    if t < int(meta["num_frames"]):
        raise RuntimeError(
            f"{video_path}: decoded only {t}/{meta['num_frames']} requested frames")


def iter_frame_dir_chunks(frame_dir: str, meta: dict, *, chunk_size: int,
                          need_model: bool, view: str = "foundation"):
    if view not in ("foundation", "review"):
        raise ValueError(f"unsupported frame view {view!r}")
    paths = meta["frame_paths"]
    t = 0
    while t < len(paths):
        t0 = t
        model_list = [] if need_model else None
        foundation_list = []
        while t < len(paths) and len(foundation_list) < chunk_size:
            if meta.get("input_color_space", "legacy") != "legacy":
                codes = read_frame_dir_codes(paths[t])
                model, foundation, review = preprocess_camera_code_views(
                    codes, meta, need_model=need_model)
            else:
                model, foundation, review = preprocess_frame_dir_path(
                    paths[t], meta, need_model=need_model)
            if need_model:
                model_list.append(model)
            foundation_list.append(review if view == "review" else foundation)
            t += 1
        yield t0, (torch.stack(model_list) if need_model else None), torch.stack(foundation_list)


def preprocess_hint_frame(frame_bgr, meta: dict) -> torch.Tensor:
    h_out, w_out = meta["shape_hw"]
    h_model, w_model = meta["model_native_hw"]
    if frame_bgr is None:
        raise RuntimeError("hint frame decode failed")
    if frame_bgr.ndim == 3:
        hint = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        hint = frame_bgr
    if hint.dtype == np.uint8:
        hint = hint.astype(np.float32) / 255.0
    elif hint.dtype == np.uint16:
        hint = hint.astype(np.float32) / 65535.0
    else:
        hint = hint.astype(np.float32)
    if hint.shape[:2] != (h_model, w_model):
        hint = cv2.resize(hint, (w_model, h_model),
                          interpolation=cv2.INTER_LANCZOS4)
    hint, _ = center_pad_to_shape(np.clip(hint, 0.0, 1.0), h_out, w_out)
    return torch.from_numpy(hint[None]).to(dtype=torch.bfloat16)


def load_initial_hint_frame(path_or_dir: str, meta: dict) -> torch.Tensor:
    paths = frame_paths(path_or_dir) if os.path.isdir(path_or_dir) else [path_or_dir]
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        raise RuntimeError(f"No hint frame found at {path_or_dir}")
    hint = read_hint_image(paths[0])
    native_hw = meta["native_hw"]
    model_hw = meta["model_native_hw"]
    if hint.shape[:2] == native_hw and model_hw != native_hw:
        hint = cv2.resize(hint, (model_hw[1], model_hw[0]),
                          interpolation=cv2.INTER_LANCZOS4)
    elif hint.shape[:2] != model_hw:
        raise ValueError(
            f"{paths[0]}: hint shape {hint.shape[:2]} does not match "
            f"native {native_hw} or model {model_hw}")
    hint, pad_check = center_pad_to_shape(
        hint, meta["shape_hw"][0], meta["shape_hw"][1])
    if pad_check != meta["pad"]:
        raise ValueError(f"{paths[0]}: hint pad {pad_check} != input pad {meta['pad']}")
    print(f"  loaded initial frame-1 hint from {paths[0]}")
    return torch.from_numpy(hint[None]).to(dtype=torch.bfloat16)


class SequentialHintVideoWindowReader:
    def __init__(self, hint_video_path: str, meta: dict):
        self.hint_video_path = hint_video_path
        self.meta = meta
        self.cap = cv2.VideoCapture(hint_video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open hint video: {hint_video_path}")
        self.start_frame = int(meta["start_frame"])
        self.n_frames = int(meta["num_frames"])
        hint_n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        required_frames = self.start_frame + self.n_frames
        if hint_n_frames > 0 and hint_n_frames < required_frames:
            raise ValueError(
                f"Hint video {hint_video_path} has only {hint_n_frames} frames, "
                f"but the source video requires {required_frames} frames "
                f"(start={self.start_frame}, num={self.n_frames})")
        if self.start_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        self.next_t = 0
        self.cache: dict[int, torch.Tensor] = {}

    def close(self):
        self.cap.release()

    def _read_until(self, t_end: int):
        while self.next_t < t_end:
            ret, frame = self.cap.read()
            if not ret:
                raise RuntimeError(
                    f"{self.hint_video_path}: failed decoding hint frame "
                    f"{self.start_frame + self.next_t}")
            self.cache[self.next_t] = preprocess_hint_frame(frame, self.meta)
            self.next_t += 1

    def skip_to(self, t: int):
        if t > self.next_t:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame + t)
            self.cache.clear()
            self.next_t = t

    def window(self, t0: int, t1: int):
        self._read_until(t1)
        hint = torch.stack([self.cache[t] for t in range(t0, t1)])
        for old_t in [k for k in self.cache if k < t0]:
            del self.cache[old_t]
        return hint


class SequentialHintFrameDirWindowReader:
    def __init__(self, hint_dir_path: str, meta: dict):
        self.hint_dir_path = hint_dir_path
        self.meta = meta
        self.paths = frame_paths(hint_dir_path)
        self.start_frame = int(meta.get("start_frame", 0))
        self.n_frames = int(meta["num_frames"])
        if self.start_frame < 0 or self.n_frames < 0:
            raise ValueError("hint start_frame and num_frames must be non-negative")
        required = self.start_frame + self.n_frames
        if len(self.paths) < required:
            raise RuntimeError(
                f"{hint_dir_path}: only {len(self.paths)} hint frames; "
                f"need {required} for start={self.start_frame}, "
                f"num_frames={self.n_frames}")
        self.next_t = 0
        self.cache: dict[int, torch.Tensor] = {}

    def close(self):
        pass

    def _read_until(self, t_end: int):
        if t_end < 0 or t_end > self.n_frames:
            raise ValueError(
                f"hint window end {t_end} is outside [0, {self.n_frames}]")
        while self.next_t < t_end:
            path = self.paths[self.start_frame + self.next_t]
            frame = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if frame is None:
                raise RuntimeError(f"{path}: failed decoding hint frame")
            self.cache[self.next_t] = preprocess_hint_frame(frame, self.meta)
            self.next_t += 1

    def skip_to(self, t: int):
        if t > self.next_t:
            self.cache.clear()
            self.next_t = t

    def window(self, t0: int, t1: int):
        if t0 < 0 or t1 < t0 or t1 > self.n_frames:
            raise ValueError(
                f"hint window [{t0}, {t1}) is outside [0, {self.n_frames}]")
        self._read_until(t1)
        hint = torch.stack([self.cache[t] for t in range(t0, t1)])
        for old_t in [k for k in self.cache if k < t0]:
            del self.cache[old_t]
        return hint


class RandomWindowReader:
    """Window access in any order on top of a forward-only window reader.

    Windows may start anywhere: a start past the reader's position is skipped
    to without preprocessing, and a start before the previous window reopens
    the reader (frames before the previous window were already evicted).
    """

    def __init__(self, factory):
        self._factory = factory
        self._reader = factory()
        self._last_t0 = 0

    def window(self, t0: int, t1: int):
        if t0 < self._last_t0:
            self._reader.close()
            self._reader = self._factory()
        self._reader.skip_to(t0)
        self._last_t0 = t0
        return self._reader.window(t0, t1)

    def close(self):
        self._reader.close()


def make_hint_reader(path: str | None, meta: dict):
    path = none_path(path)
    if path is None:
        return None
    if os.path.isdir(path):
        return SequentialHintFrameDirWindowReader(path, meta)
    return SequentialHintVideoWindowReader(path, meta)


def window_starts(T_all: int, chunk: int, stride: int) -> list[int]:
    T_all, chunk, stride = int(T_all), int(chunk), int(stride)
    if T_all < 0:
        raise ValueError(f"frame count must be non-negative, got {T_all}")
    validate_hann_window(chunk, stride)
    if T_all <= chunk:
        return [0]
    starts = list(range(0, T_all - chunk + 1, stride))
    if starts[-1] != T_all - chunk:
        starts.append(T_all - chunk)
    return starts


def validate_hann_window(chunk: int, stride: int) -> None:
    """Reject invalid temporal window settings before inference starts."""
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    if stride < 1 or stride > chunk:
        raise ValueError(f"stride must satisfy 1 <= stride <= chunk, got {stride} for chunk {chunk}")


def taper_weights(Tc: int, overlap: int, *, is_first: bool, is_last: bool,
                  device=None, dtype=torch.float32) -> torch.Tensor:
    w = torch.ones(Tc, device=device, dtype=dtype)
    if overlap <= 0 or Tc <= 1:
        return w
    n = min(overlap, Tc)
    ramp = 0.5 * (1.0 - torch.cos(
        math.pi * (torch.arange(n, device=device, dtype=dtype) + 1) / (overlap + 1)
    ))
    if not is_first:
        w[:n] = ramp
    if not is_last:
        w[Tc - n:] = ramp.flip(0)
    return w


class ThreadedVideoWriter(_QueuedWriter):
    def __init__(self, path: str, fps: float, size: tuple[int, int],
                 cfg: WriterConfig, *, maxsize: int = 2, channels: int = 3,
                 color_trc: str | None = None, tag_color: bool = True,
                 prores: bool = False):
        self.path = path
        self.fps = float(fps)
        self.size = size
        self.cfg = cfg
        self.maxsize = maxsize
        self.channels = channels
        self.color_trc = color_trc
        self.tag_color = bool(tag_color)
        self.prores = bool(prores) or channels == 4
        self.proc = None
        self.written_frames = 0
        self._init_queue(maxsize)
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self._start()

    def _start(self):
        require_ffmpeg(self.cfg.ffmpeg_bin)
        w, h = self.size
        
        in_pix_fmt = "bgra64le" if self.channels == 4 else "bgr48le"
        
        cmd = [
            self.cfg.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-nostats", "-f", "rawvideo", "-pix_fmt", in_pix_fmt,
            "-s:v", f"{w}x{h}", "-r", f"{self.fps:.8f}", "-i", "pipe:0",
            "-an"
        ]
        
        if self.prores:
            cmd.extend([
                "-c:v", "prores_ks",
                "-profile:v", "4",
                "-pix_fmt", "yuva444p10le" if self.channels == 4 else "yuv444p10le",
                "-alpha_bits", "16" if self.channels == 4 else "0",
            ])
        else:
            cmd.extend([
                "-c:v", self.cfg.codec,
                "-preset", self.cfg.preset,
                "-pix_fmt", self.cfg.pix_fmt
            ])
            if self.cfg.bitrate:
                cmd.extend(["-b:v", self.cfg.bitrate])
            else:
                cmd.extend(["-crf", str(int(self.cfg.crf))])
                
        cmd.extend(["-threads", str(max(1, self.cfg.threads))])
        # YUV matrix metadata is independent from the RGB primaries/transfer.
        # Camera-log source encodes keep BT.709 Y'CbCr matrix conversion but
        # omit primaries/TRC tags rather than falsely labelling camera RGB.
        cmd.extend(["-colorspace", "bt709"])
        if self.tag_color:
            trc = self.color_trc if self.color_trc is not None else "iec61966-2-1"
            # Set frame-level properties as well as stream/container tags.
            # ProRes MOV writers otherwise emit the transfer tag in `colr`
            # while leaving the encoded frame properties unspecified.
            cmd.extend(["-vf", f"setparams=color_primaries=bt709:color_trc={trc}"])
            cmd.extend(["-color_primaries", "bt709", "-color_trc", trc,
                        "-movflags", "+write_colr"])
        cmd.append(self.path)
        
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.thread.start()

    def _worker(self):
        try:
            while True:
                item = self.q.get()
                try:
                    if item is None:
                        return
                    self.proc.stdin.write(memoryview(item))
                    self.written_frames += item.shape[0]
                finally:
                    self.q.task_done()
        except Exception as exc:
            self._record_error(exc)
        finally:
            # A failed worker must release every queue slot so blocked callers
            # can wake, observe the failure, and return.
            self._drain_pending()

    def write(self, frame: np.ndarray):
        self.write_many(frame[None])

    def write_many(self, frames: np.ndarray):
        arr = np.ascontiguousarray(frames)
        if arr.ndim != 4 or arr.shape[-1] != self.channels:
            raise ValueError(
                f"expected batched frames as NHWC uint16 with {self.channels} channels, got {arr.shape}")
        if arr.dtype != np.uint16:
            raise ValueError(f"expected uint16 frames, got {arr.dtype}")
        with self._submit_lock:
            self._enqueue(arr)

    def release(self, abort: bool = False):
        with self._release_lock:
            if self._released:
                if self.err is not None:
                    raise self.err
                return
            if abort:
                # Fence blocked submitters before waiting for their submit lock;
                # their bounded put loop will observe _closing and return.
                self._closing = True
                with self._submit_lock:
                    pass
                if self.proc is not None and self.proc.poll() is None:
                    try:
                        self.proc.terminate()
                    except OSError as exc:
                        if self.proc.poll() is None:
                            self._record_error(exc)
                    if self.proc.poll() is None:
                        try:
                            self.proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            self.proc.kill()
                            self.proc.wait()
                self._drain_pending()
            else:
                with self._submit_lock:
                    self._closing = True
            if self.thread.is_alive():
                try:
                    self._enqueue(None, internal=True)
                except Exception as exc:
                    self._record_error(exc)
            # Successful close deliberately has no wall-clock cutoff: accepted
            # writes must drain before the encoder receives EOF.
            self.thread.join()
            if self.proc is not None:
                if self.proc.stdin is not None and not self.proc.stdin.closed:
                    try:
                        self.proc.stdin.close()
                    except Exception as exc:
                        self._record_error(exc)
                if self.err is not None and self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait()
                else:
                    rc = self.proc.wait()
                    if rc != 0:
                        self._record_error(RuntimeError(
                            f"ffmpeg writer failed with exit code {rc}: {self.path}"))
            self._released = True
            if self.err is not None:
                raise self.err


class ExrSequenceWriter(_QueuedWriter):
    """Writes float frames as an OpenEXR image sequence (scene-referred, unclamped).

    Accepts NHWC float32 batches with `channels` channels in BGR(A) order,
    matching the layout convention of ThreadedVideoWriter/cv2. Values are
    written as-is: no clamping and no quantization. `dtype` selects the EXR
    pixel type: "half" (float16, VFX standard) or "float" (full float32).
    """

    def __init__(self, dir_path: str, fps: float, size: tuple[int, int], *,
                 channels: int = 3, dtype: str = "half", maxsize: int = 2,
                 frame_name: str = "frame", workers: int | None = None):
        if dtype not in ("half", "float"):
            raise ValueError(f"exr dtype must be 'half' or 'float', got {dtype!r}")
        self.dir_path = str(dir_path)
        self.path = self.dir_path  # for logging parity with ThreadedVideoWriter
        self.size = size
        self.channels = channels
        self.frame_name = frame_name
        exr_type = (cv2.IMWRITE_EXR_TYPE_HALF if dtype == "half"
                    else cv2.IMWRITE_EXR_TYPE_FLOAT)
        self.clamp_half = dtype == "half"
        self.imwrite_params = [
            cv2.IMWRITE_EXR_TYPE, exr_type,
            cv2.IMWRITE_EXR_COMPRESSION, cv2.IMWRITE_EXR_COMPRESSION_ZIP,
        ]
        os.makedirs(self.dir_path, exist_ok=True)
        self.frame_idx = 0
        self.written_frames = 0
        if workers is None:
            workers = min(4, os.cpu_count() or 1)
        if int(workers) < 1:
            raise ValueError(f"exr workers must be >= 1, got {workers}")
        self.workers = int(workers)
        self._count_lock = threading.Lock()
        self._init_queue(maxsize)
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _write_frame(self, out_path: str, frame: np.ndarray):
        try:
            if not cv2.imwrite(out_path, frame, self.imwrite_params):
                raise RuntimeError(f"cv2.imwrite failed: {out_path}")
        except Exception as exc:
            # Surface the failure to producers without waiting for the worker.
            self._record_error(exc)
            raise
        with self._count_lock:
            self.written_frames += 1

    def _worker(self):
        # Each file is still written whole by one thread from the same array,
        # so the output is identical for any worker count.
        pool = ThreadPoolExecutor(max_workers=self.workers) if self.workers > 1 else None
        inflight: deque = deque()
        try:
            while True:
                item = self.q.get()
                try:
                    if item is None:
                        while inflight:
                            inflight.popleft().result()
                        return
                    idx0, arr = item
                    if self.clamp_half:
                        # float16 overflows to inf above 65504; keep half EXRs finite
                        arr = np.clip(arr, -65504.0, 65504.0)
                    for j in range(arr.shape[0]):
                        out_path = os.path.join(
                            self.dir_path, f"{self.frame_name}_{idx0 + j:06d}.exr")
                        frame = np.ascontiguousarray(arr[j])
                        if frame.shape[-1] == 1:
                            frame = frame[..., 0]
                        if pool is None:
                            self._write_frame(out_path, frame)
                            continue
                        inflight.append(pool.submit(self._write_frame, out_path, frame))
                        while len(inflight) >= 2 * self.workers:
                            inflight.popleft().result()
                        if self.err is not None:
                            raise self.err
                finally:
                    self.q.task_done()
        except Exception as exc:
            self._record_error(exc)
        finally:
            if pool is not None:
                # In-flight writes finish before the thread ends, so release()
                # (which joins this thread) never returns while a file is
                # still being written. Normal exit already awaited them all.
                pool.shutdown(wait=True, cancel_futures=True)
            self._drain_pending()

    def write_many(self, frames: np.ndarray):
        arr = np.ascontiguousarray(frames)
        if arr.ndim != 4 or arr.shape[-1] != self.channels:
            raise ValueError(
                f"expected batched frames as NHWC float32 with "
                f"{self.channels} channels, got {arr.shape}")
        if arr.dtype != np.float32:
            raise ValueError(f"expected float32 frames, got {arr.dtype}")
        with self._submit_lock:
            idx0 = self.frame_idx
            self._enqueue((idx0, arr))
            self.frame_idx += arr.shape[0]

    def write(self, frame: np.ndarray):
        self.write_many(frame[None])

    def release(self, abort: bool = False):
        with self._release_lock:
            if self._released:
                if self.err is not None:
                    raise self.err
                return
            if abort:
                self._closing = True
                with self._submit_lock:
                    pass
                # The in-progress cv2.imwrite call cannot safely be cancelled;
                # discard only frames that have not begun writing.
                self._drain_pending()
            else:
                with self._submit_lock:
                    self._closing = True
            if self.thread.is_alive():
                try:
                    self._enqueue(None, internal=True)
                except Exception as exc:
                    self._record_error(exc)
            self.thread.join()
            self._released = True
            if self.err is not None:
                raise self.err


def color_chw_to_bgr(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.moveaxis(x, 0, -1), 0, 1)
    return cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def gray_1hw_to_bgr(x: np.ndarray) -> np.ndarray:
    x = np.clip(x[0], 0, 1)
    return cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def make_checker(H: int, W: int, size: int = 64,
                 light: float = 0.75, dark: float = 0.5) -> np.ndarray:
    y, x = np.indices((H, W))
    mask = (((y // size) + (x // size)) % 2 == 0).astype(np.float32)
    gray = mask * light + (1.0 - mask) * dark
    return np.stack([gray, gray, gray], axis=0).astype(np.float32)


def composite_over_checker_srgb(fg_srgb_chw: np.ndarray, alpha_1hw: np.ndarray,
                                checker_chw: np.ndarray) -> np.ndarray:
    fg_lin = cu.srgb_to_linear(fg_srgb_chw)
    bg_lin = cu.srgb_to_linear(checker_chw)
    alpha = np.clip(alpha_1hw, 0.0, 1.0)
    comp_lin = fg_lin * alpha + bg_lin * (1.0 - alpha)
    return np.clip(cu.linear_to_srgb(np.maximum(comp_lin, 0.0)), 0.0, 1.0)


def corridorkey_despill_average_srgb(fg_srgb_chw: np.ndarray,
                                     strength: float = 0.5) -> np.ndarray:
    if strength <= 0.0:
        return fg_srgb_chw
    r = fg_srgb_chw[0]
    g = fg_srgb_chw[1]
    b = fg_srgb_chw[2]
    spill = np.maximum(g - (r + b) * 0.5, 0.0)
    full = np.stack([r + spill * 0.5, g - spill, b + spill * 0.5], axis=0)
    if strength >= 1.0:
        return full.astype(np.float32, copy=False)
    return fg_srgb_chw * (1.0 - strength) + full * strength
