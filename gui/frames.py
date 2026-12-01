"""Frames for the viewer: videos and image sequences, decoded off the UI thread."""
from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import nullcontext
import shutil
import subprocess
import threading
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # as corridorkey.video_io does

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QImage

from .clips import frame_files
from corridorkey.media_probe import positive_fps, validate_video, passthrough_args
from corridorkey.camera_color import PROFILES, decode_to_working
from corridorkey.camera_video import CameraVideoReader, read_frame_dir_codes
from corridorkey.outputs import output_read_guard, validate_output_revision

_MAX_OPEN = 6
_CUTOUT_CACHE_BYTES = 32 * 1024 * 1024
_EXACT_COUNTS: OrderedDict[tuple, int] = OrderedDict()
_EXACT_COUNTS_LOCK = threading.Lock()


def _video_identity(path: Path) -> tuple | None:
    try:
        path = path.resolve()
        stat = path.stat()
        return str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
    except OSError:
        return None


def _cached_exact_count(identity: tuple | None) -> int | None:
    with _EXACT_COUNTS_LOCK:
        count = _EXACT_COUNTS.get(identity)
        if count is not None:
            _EXACT_COUNTS.move_to_end(identity)
        return count


def _remember_exact_count(identity: tuple | None, count: int) -> None:
    if identity is None or count <= 0:
        return
    with _EXACT_COUNTS_LOCK:
        _EXACT_COUNTS[identity] = count
        _EXACT_COUNTS.move_to_end(identity)
        while len(_EXACT_COUNTS) > 128:
            _EXACT_COUNTS.popitem(last=False)


def _srgb_encode(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _srgb_decode(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def to_rgb8(img: np.ndarray, linear_float: bool) -> np.ndarray:
    """A decoded frame (gray/BGR/BGRA; 8-bit, 16-bit or float) as display RGB.
    Float frames are scene-linear EXR, so they get an sRGB encode unless they
    are mattes (linear_float=False)."""
    if img.ndim == 2:
        img = img[:, :, None]
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    img = img[:, :, :3]  # alpha is not shown
    if img.dtype == np.uint8:
        out = img
    elif img.dtype == np.uint16:
        out = (img >> 8).astype(np.uint8)
    else:
        x = img.astype(np.float32)
        if linear_float:
            x = _srgb_encode(x)
        out = (np.clip(x, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    return np.ascontiguousarray(out[:, :, ::-1])


def _camera_display8(rgb_codes: np.ndarray, profile_id: str,
                     transform: bool | str) -> np.ndarray:
    """Camera RGB codes to display RGB8. True retains the legacy display path.

    Named OpenDRT transforms map scene-referred input/output previews; already
    mapped exports request True and only receive their transfer encoding.
    """
    if transform:
        linear = (_srgb_decode(rgb_codes) if profile_id == "srgb" else
                  rgb_codes if profile_id == "linear_rec709" else
                  decode_to_working(rgb_codes, profile_id))
        if isinstance(transform, str) and transform != "legacy":
            from corridorkey.display_mapping import map_scene_to_display_linear
            rgb = _srgb_encode(map_scene_to_display_linear(linear, transform))
        else:
            rgb = _srgb_encode(linear)
    else:
        rgb = rgb_codes
    return np.ascontiguousarray((np.clip(rgb, 0, 1) * 255 + .5).astype(np.uint8))


def _camera_codes_from_bgr(img: np.ndarray) -> np.ndarray:
    rgb = np.asarray(img[:, :, :3])[:, :, ::-1]
    if rgb.dtype == np.uint8:
        return rgb.astype(np.float32) / 255
    if rgb.dtype == np.uint16:
        return rgb.astype(np.float32) / 65535
    return rgb.astype(np.float32, copy=False)


def _linear_display8(img: np.ndarray, transform: bool | str = True) -> np.ndarray:
    """Interpret integer or float BGR pixels as linear Rec.709 for display."""
    rgb = _camera_codes_from_bgr(img)
    if isinstance(transform, str) and transform != "legacy":
        from corridorkey.display_mapping import map_scene_to_display_linear
        rgb = map_scene_to_display_linear(rgb, transform)
    return np.ascontiguousarray((np.clip(_srgb_encode(rgb), 0, 1) * 255 + .5).astype(np.uint8))


def _camera_checker8(img: np.ndarray, profile_id: str, transform: bool | str = True,
                     premultiplied: bool = False) -> np.ndarray:
    codes = _camera_codes_from_bgr(img)
    if premultiplied and img.ndim == 3 and img.shape[2] >= 4:
        # The engine premultiplied the camera-encoded codes; recover straight
        # codes before the camera decode, which is not linear in alpha.
        peak = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0
        a = (img[:, :, 3].astype(np.float32) / peak)[:, :, None]
        codes = np.where(a > 1e-6, codes / np.maximum(a, 1e-6), 0.0).astype(np.float32)
    working = decode_to_working(codes, profile_id)
    alpha = (img[:, :, 3].astype(np.float32) / (np.iinfo(img.dtype).max
             if np.issubdtype(img.dtype, np.integer) else 1.0)
             if img.ndim == 3 and img.shape[2] >= 4 else np.ones(img.shape[:2], np.float32))
    linear_bgra = np.dstack((working[:, :, ::-1], alpha))
    return to_cutout_checker8(linear_bgra, linear=True, display_transform=transform)


def alpha_mode_of(entry: dict | None) -> str:
    """"premultiplied" or "straight" from a manifest output entry (older
    renders have "alpha": "straight" or nothing)."""
    if isinstance(entry, dict):
        mode = entry.get("alpha_mode") or entry.get("alpha")
        if mode == "premultiplied":
            return "premultiplied"
    return "straight"


def to_cutout_checker8(img: np.ndarray, checker_size: int = 16, linear: bool = False,
                       source_transfer: str | None = None,
                       display_transform: bool | str = True,
                       premultiplied: bool = False) -> np.ndarray:
    """Composite a cutout over a checker in linear light.

    By default, integer cutouts are display-coded sRGB and floating point EXRs
    are scene-linear. A sidecar can explicitly override that transfer function.
    Straight alpha: rgb*a + bg*(1-a). Premultiplied: rgb + bg*(1-a), in the
    domain the engine premultiplied in (encoded values for display-coded
    video, linear light for EXR/linear sources).
    """
    if img.ndim == 2:
        img = img[:, :, None]
    height, width = img.shape[:2]
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    integer = np.issubdtype(img.dtype, np.integer)
    scale = float(np.iinfo(img.dtype).max) if integer else 1.0
    columns = np.arange(width, dtype=np.uint32)[None, :] // checker_size
    # Work in row tiles: 8K 16-bit/float sources otherwise need several GB of
    # temporary float arrays just to produce a display-sized RGB image.
    for top in range(0, height, 128):
        bottom = min(height, top + 128)
        tile = img[top:bottom]
        if tile.shape[2] == 1:
            bgr = np.repeat(tile, 3, axis=2)
            alpha = np.ones(tile.shape[:2], dtype=np.float32)
        else:
            bgr = tile[:, :, :3]
            if tile.shape[2] >= 4:
                alpha = tile[:, :, 3].astype(np.float32) / scale if integer else tile[:, :, 3].astype(np.float32)
            else:
                alpha = np.ones(tile.shape[:2], dtype=np.float32)
        foreground = bgr.astype(np.float32) / scale
        encoded = source_transfer == "srgb" or (source_transfer is None and integer and not linear)
        mapping = isinstance(display_transform, str) and display_transform != "legacy"
        row = np.arange(top, bottom, dtype=np.uint32)[:, None] // checker_size
        light = ((row + columns) & 1) == 0
        checker = np.where(light[:, :, None], 0.72, 0.48).astype(np.float32)
        alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
        if premultiplied and encoded:
            composite = _srgb_decode(foreground + checker * (1.0 - alpha))
            if mapping:
                from corridorkey.display_mapping import map_scene_to_display_linear
                composite = map_scene_to_display_linear(composite[..., ::-1], display_transform)[..., ::-1]
        else:
            if encoded:
                foreground = _srgb_decode(foreground)
            if mapping:
                from corridorkey.display_mapping import map_scene_to_display_linear
                foreground = map_scene_to_display_linear(foreground[..., ::-1], display_transform)[..., ::-1]
            background = _srgb_decode(checker) * (1.0 - alpha)
            composite = foreground + background if premultiplied else foreground * alpha + background
        rgb[top:bottom] = (_srgb_encode(composite) * 255 + 0.5).astype(np.uint8)
    return np.ascontiguousarray(rgb[:, :, ::-1])


class FrameSource:
    """Random access to a video file or a folder of frames."""

    def __init__(self, path: Path, linear_float: bool = True, cutout: bool = False,
                 sequence_fps: float = 24.0, cutout_linear: bool = False,
                 profile_id: str = "legacy", display_transform: bool | str = True,
                 input_range: str = "auto", *, manifest_entry: dict | None = None):
        self.path = Path(path)
        self.linear_float = linear_float
        self.cutout = cutout
        self.cutout_linear = cutout_linear
        self.alpha_mode = alpha_mode_of(manifest_entry)
        self.profile_id = profile_id
        self.display_transform = display_transform
        self.input_range = input_range
        self._camera_reader: CameraVideoReader | None = None
        self.files = frame_files(self.path) if self.path.is_dir() else None
        self.cap = None
        self._ffmpeg: subprocess.Popen | None = None
        self._ffmpeg_next = 0
        self._cutout_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._interrupted = threading.Event()
        self._next = 0
        self.exact_count: int | None = None
        self._count_callback = None
        self._count_lock = threading.Lock()
        self._count_proc: subprocess.Popen | None = None
        self._count_cancel = threading.Event()
        self._count_thread: threading.Thread | None = None
        self._count_scan_finished = threading.Event()
        self._identity = None
        if self.files is None:
            video_info = validate_video(self.path)
            self._identity = _video_identity(self.path)
            self.cap = cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():
                raise OSError(f"Cannot open {self.path.name}")
            reported_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            reported_fps = (positive_fps(self.cap.get(cv2.CAP_PROP_FPS))
                            or positive_fps(getattr(video_info, "fps", None)) or 24.0)
            manifest_count = manifest_entry.get("frame_count") if manifest_entry else None
            manifest_fps = manifest_entry.get("native_fps") if manifest_entry else None
            self.count = (manifest_count if isinstance(manifest_count, int) and manifest_count > 0
                          else reported_count)
            self.fps = positive_fps(manifest_fps) or reported_fps
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            # CAP_PROP_FRAME_COUNT can include samples hidden by MP4 edit lists.
            # Count in the background so the first preview frame is still fast.
            cached_count = _cached_exact_count(self._identity) if manifest_entry is None else None
            if manifest_entry is not None:
                # The committed manifest count is authoritative for this output
                # revision. Do not run an ffmpeg scan against a path that may be
                # atomically replaced after the read guard is released.
                self.exact_count = self.count
                self._count_scan_finished.set()
            elif cached_count is not None:
                self.exact_count = self.count = cached_count
                self._count_scan_finished.set()
            elif self.path.is_file() and shutil.which("ffmpeg"):
                self._count_thread = threading.Thread(
                    target=self._count_video_frames, name="preview-frame-count", daemon=True)
                self._count_thread.start()
            else:
                self._count_scan_finished.set()
        else:
            self._count_scan_finished.set()
            if not self.files:
                raise OSError(f"No frames in {self.path.name}")
            manifest_count = manifest_entry.get("frame_count") if manifest_entry else None
            manifest_fps = manifest_entry.get("native_fps") if manifest_entry else None
            self.count = (manifest_count if isinstance(manifest_count, int) and manifest_count > 0
                          else len(self.files))
            self.exact_count = self.count if manifest_entry is not None else None
            self.fps = positive_fps(manifest_fps) or positive_fps(sequence_fps) or 24.0

    @property
    def count_scan_finished(self) -> bool:
        return self._count_scan_finished.is_set()

    def set_count_callback(self, callback) -> None:
        """Set a callback for scan completion (count or None if unavailable)."""
        with self._count_lock:
            self._count_callback = callback
            count = self.exact_count
            finished = self._count_scan_finished.is_set()
        if finished:
            callback(count)

    def _count_video_frames(self) -> None:
        try:
            if self._count_cancel.is_set():
                return
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                return
            proc = subprocess.Popen(
                [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
                 "-i", str(self.path), "-map", "0:v:0", "-an", "-sn", "-dn",
                 *passthrough_args(ffmpeg), "-nostats", "-progress", "pipe:1",
                 "-f", "null", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            with self._count_lock:
                self._count_proc = proc
                cancel_now = self._count_cancel.is_set()
            if cancel_now:
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        pass
                try:
                    stdout, stderr = proc.communicate(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    stdout, stderr = proc.communicate()
            else:
                stdout, stderr = proc.communicate()
            if self._count_cancel.is_set() or proc.returncode != 0 or stderr.strip():
                return
            progress = dict(line.split("=", 1) for line in stdout.splitlines() if "=" in line)
            count = int(progress["frame"].strip())
            if progress.get("progress") != "end" or count <= 0:
                return
            if self._identity != _video_identity(self.path):
                return  # A result from a replaced file cannot describe its successor.
            _remember_exact_count(self._identity, count)
            with self._count_lock:
                self.exact_count = self.count = count
        except (OSError, KeyError, ValueError, subprocess.SubprocessError):
            # A preview count is advisory. Keep OpenCV's metadata and surface
            # actual frame decode failures if exact counting is unavailable.
            return
        finally:
            with self._count_lock:
                self._count_proc = None
                self._count_scan_finished.set()
                callback = self._count_callback
                count = self.exact_count
            if callback is not None:
                callback(count)

    def _cancel_count(self) -> None:
        self._request_count_cancel()
        with self._count_lock:
            proc = self._count_proc
        if proc is not None:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
        thread = self._count_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.2)

    def _request_count_cancel(self) -> None:
        """Ask the scan to stop without waiting; safe while loader locks are held."""
        self._count_cancel.set()
        with self._count_lock:
            proc = self._count_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass

    def read(self, index: int) -> np.ndarray:
        if self._interrupted.is_set():
            raise OSError("Frame decode stopped")
        premult = self.alpha_mode == "premultiplied"
        if self.cutout and self.files is None:
            image = self._read_video_cutout(index)
            if self.profile_id != "legacy":
                if self.profile_id in PROFILES:
                    return _camera_checker8(image, self.profile_id, self.display_transform, premult)
                transfer = "linear" if self.profile_id == "linear_rec709" else "srgb"
                return to_cutout_checker8(image, linear=transfer == "linear", source_transfer=transfer,
                                         display_transform=self.display_transform,
                                         premultiplied=premult)
            return to_cutout_checker8(image, linear=self.cutout_linear, premultiplied=premult)
        if self.cutout and self.files is not None and self.profile_id in PROFILES and self.profile_id != "legacy":
            data = np.fromfile(str(self.files[index]), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise OSError(f"Cannot decode frame {index + 1}")
            return _camera_checker8(img, self.profile_id, self.display_transform, premult)
        if ((self.profile_id in PROFILES and self.profile_id != "legacy")
                or (self.profile_id == "linear_rec709" and self.files is None)):
            if self.files is not None:
                codes = read_frame_dir_codes(str(self.files[index]))
                return _camera_display8(codes, self.profile_id, self.display_transform)
            if index < (self._camera_reader.next_index if self._camera_reader else 0):
                self._camera_reader.close()
                self._camera_reader = None
            if self._camera_reader is None:
                self._camera_reader = CameraVideoReader(
                    str(self.path), width=self.width, height=self.height,
                    input_range=self.input_range, total_frames=self.count)
            codes = self._camera_reader.read_code_frame(index)
            return _camera_display8(codes, self.profile_id, self.display_transform)
        if self.files is not None:
            # imdecode copes with non-ASCII paths, which cv2.imread does not on Windows.
            data = np.fromfile(str(self.files[index]), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        else:
            if index != self._next:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, img = self.cap.read()
            self._next = index + 1
            img = img if ok else None
        if img is None:
            raise OSError(f"Cannot decode frame {index + 1}")
        if self.profile_id in PROFILES and self.profile_id != "legacy":
            codes = _camera_codes_from_bgr(img)
            return _camera_display8(codes, self.profile_id, self.display_transform)
        if self.profile_id == "linear_rec709":
            if self.cutout:
                return to_cutout_checker8(img, linear=True, display_transform=self.display_transform,
                                         premultiplied=premult)
            return _linear_display8(img, self.display_transform)
        if self.profile_id in ("srgb", "matte"):
            if self.cutout:
                return to_cutout_checker8(img, linear=False, source_transfer="srgb",
                                         display_transform=self.display_transform,
                                         premultiplied=premult)
            if self.profile_id == "srgb" and isinstance(self.display_transform, str):
                return _camera_display8(_camera_codes_from_bgr(img), "srgb", self.display_transform)
            return to_rgb8(img, linear_float=False)
        return (to_cutout_checker8(img, linear=self.cutout_linear, premultiplied=premult)
                if self.cutout else to_rgb8(img, self.linear_float))

    def _read_video_cutout(self, index: int) -> np.ndarray:
        if self._interrupted.is_set():
            raise OSError("Frame decode stopped")
        cached = self._cutout_cache.get(index)
        if cached is not None:
            self._cutout_cache.move_to_end(index)
            return cached
        if index < self._ffmpeg_next:
            self._stop_ffmpeg()
        high_depth = self.profile_id != "legacy" or self.cutout_linear
        if self._ffmpeg is None:
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise OSError("Cutout video preview needs ffmpeg on PATH to preserve alpha")
            self._ffmpeg = subprocess.Popen(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(self.path),
                 "-map", "0:v:0", *passthrough_args(ffmpeg), "-f", "rawvideo", "-pix_fmt", "bgra64le" if high_depth else "bgra", "pipe:1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
            )
            if self._interrupted.is_set():
                self._ffmpeg.terminate()
            self._ffmpeg_next = 0
        frame_size = self.width * self.height * 4 * (2 if high_depth else 1)
        requested = None
        while self._ffmpeg_next <= index:
            if self._interrupted.is_set():
                self._stop_ffmpeg()
                raise OSError("Frame decode stopped")
            parts = bytearray()
            while len(parts) < frame_size:
                chunk = self._ffmpeg.stdout.read(frame_size - len(parts))
                if not chunk:
                    break
                parts.extend(chunk)
            raw = bytes(parts)
            if len(raw) != frame_size:
                self._stop_ffmpeg()
                raise OSError(f"ffmpeg could not decode cutout frame {self._ffmpeg_next + 1}")
            bgra = np.frombuffer(raw, dtype="<u2" if high_depth else np.uint8).reshape(
                self.height, self.width, 4).copy()
            current = self._ffmpeg_next
            self._ffmpeg_next += 1
            if current == index:
                requested = bgra
            self._cutout_cache[current] = bgra
            self._cutout_cache.move_to_end(current)
            while sum(frame.nbytes for frame in self._cutout_cache.values()) > _CUTOUT_CACHE_BYTES:
                self._cutout_cache.popitem(last=False)
        return self._cutout_cache.get(index, requested)

    def _stop_ffmpeg(self) -> None:
        proc, self._ffmpeg = self._ffmpeg, None
        if proc is None:
            return
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1)
        self._ffmpeg_next = 0

    def close(self) -> None:
        reader, self._camera_reader = self._camera_reader, None
        cap, self.cap = self.cap, None
        finalizers = [self._cancel_count, self._stop_ffmpeg]
        if reader is not None:
            finalizers.append(reader.close)
        if cap is not None:
            finalizers.append(cap.release)
        errors = []
        for close in finalizers:
            try:
                close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def interrupt(self) -> None:
        """Interrupt the FFmpeg reader; VideoCapture stays owned by its reader thread."""
        self._interrupted.set()
        self._request_count_cancel()
        proc = self._ffmpeg
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        reader = self._camera_reader
        if reader is not None and reader.proc is not None and reader.proc.poll() is None:
            try:
                reader.proc.terminate()
            except ProcessLookupError:
                pass


class FrameLoader(QObject):
    """Decodes one frame at a time on a worker thread. A new request replaces
    one still waiting, so scrubbing never queues up stale frames."""

    loaded = Signal(str, int, int, float, QImage)   # path, index, frame count, fps, image
    failed = Signal(str, str)                       # path, message
    count_corrected = Signal(str, int)              # path, exact decodable frame count
    _loaded_for_generation = Signal(int, str, int, int, float, QImage)
    _failed_for_generation = Signal(int, str, str)
    _count_for_generation = Signal(int, str, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cond = threading.Condition()
        self._request: tuple[str, int, bool, bool, float, bool, str, bool, str, int] | None = None
        self._latest_request: tuple | None = None
        self._delivered_exact_count: tuple[int, str, int] | None = None
        self._release = False
        self._alive = True
        self._sources: dict[str, FrameSource] = {}
        self._active_lock = threading.Lock()
        self._active_source: FrameSource | None = None
        self._active_generation: int | None = None
        self._shutdown_event = threading.Event()
        self._generation = 0
        self._pending_count_failures: dict[int, tuple[tuple, str]] = {}
        self._loaded_for_generation.connect(self._deliver_loaded, Qt.ConnectionType.QueuedConnection)
        self._failed_for_generation.connect(self._deliver_failed, Qt.ConnectionType.QueuedConnection)
        self._count_for_generation.connect(self._deliver_count, Qt.ConnectionType.QueuedConnection)
        self._thread = threading.Thread(target=self._run, name="frame-loader", daemon=True)
        self._thread.start()

    def request(self, path: Path, index: int, linear_float: bool = True,
                cutout: bool = False, sequence_fps: float = 24.0,
                cutout_linear: bool = False, profile_id: str = "legacy",
                display_transform: bool | str = True, input_range: str = "auto",
                output_revision: tuple[str, str, str, str] | None = None) -> None:
        with self._cond:
            self._generation += 1
            generation = self._generation
            self._request = (str(path), index, linear_float, cutout,
                             sequence_fps, cutout_linear, profile_id,
                             display_transform, input_range, output_revision, generation)
            self._latest_request = self._request
            self._pending_count_failures.clear()
            self._interrupt_active_before(generation)
            self._cond.notify()

    def release(self) -> None:
        """Close every open file, e.g. before infer.py rewrites a clip's outputs."""
        with self._cond:
            self._release = True
            self._generation += 1
            self._request = None
            generation = self._generation
            self._interrupt_active_before(generation)
            self._cond.notify()

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._cond:
            self._alive = False
            self._generation += 1
            self._request = None
            generation = self._generation
            self._interrupt_active_before(generation)
            self._cond.notify()
        self._thread.join(timeout=1.8)

    def _interrupt_active_before(self, generation: int) -> None:
        with self._active_lock:
            if (self._active_source is not None and self._active_generation is not None and
                    self._active_generation < generation):
                self._active_source.interrupt()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._alive and self._request is None and not self._release:
                    self._cond.wait()
                if not self._alive:
                    break
                request, self._request = self._request, None
                release, self._release = self._release, False
            if release:
                sources, self._sources = self._sources, {}
                for source in sources.values():
                    self._safe_close(source)
            if request is not None:
                self._load(*request)
        for source in self._sources.values():
            self._safe_close(source)

    @staticmethod
    def _safe_close(source: FrameSource) -> None:
        try:
            source.close()
        except Exception:
            # A broken decoder must not kill the loader and prevent later clips
            # from being previewed.
            pass

    def _load(self, path: str, index: int, linear_float: bool, cutout: bool,
              sequence_fps: float, cutout_linear: bool, profile_id: str,
              display_transform: bool | str, input_range: str,
              output_revision: tuple[str, str, str, str] | None,
              generation: int) -> None:
        source = None
        try:
            if self._is_stale(generation):
                return
            guard = (output_read_guard(Path(output_revision[0]), output_revision[1],
                                       output_revision[2], output_revision[3])
                     if output_revision is not None else nullcontext(None))
            with guard as manifest_entry:
                source = self._sources.get(path)
                identity = getattr(source, "_identity", None)
                if (source is not None and (source.linear_float != linear_float or
                        source.cutout != cutout or source.cutout_linear != cutout_linear or
                        source._interrupted.is_set() or source.profile_id != profile_id or
                        source.display_transform != display_transform or source.input_range != input_range or
                        getattr(source, "_output_revision", None) != output_revision or
                        (identity is not None and identity != _video_identity(Path(path))))):
                    self._sources.pop(path, None)
                    self._safe_close(source)
                    source = None
                if source is None:
                    frame_source_args = (Path(path), linear_float, cutout, sequence_fps,
                                         cutout_linear, profile_id, display_transform, input_range)
                    if manifest_entry is None:
                        source = FrameSource(*frame_source_args)
                    else:
                        source = FrameSource(*frame_source_args, manifest_entry=manifest_entry)
                    self._sources[path] = source
                    source._output_revision = output_revision
                    if len(self._sources) > _MAX_OPEN:
                        oldest = next(iter(self._sources))
                        self._safe_close(self._sources.pop(oldest))
                elif source.files is not None and manifest_entry is None:
                    source.fps = sequence_fps
                if manifest_entry is None:
                    set_count_callback = getattr(source, "set_count_callback", None)
                    if set_count_callback is not None:
                        set_count_callback(
                            lambda count, p=path, g=generation: self._on_exact_count(p, g, count))
                with self._active_lock:
                    self._active_source = source
                    self._active_generation = generation
                if self._is_stale(generation):
                    source.interrupt()
                    return
                index = max(0, min(index, source.count - 1))
                rgb = source.read(index)
            # Leave the output lock before creating/emitting the Qt snapshot.
            if self._is_stale(generation):
                return
            h, w, _ = rgb.shape
            image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self._loaded_for_generation.emit(generation, path, index, source.count,
                                             source.fps, image)
        except Exception as exc:  # a bad frame must not kill the loader thread
            if self._is_stale(generation):
                return
            if output_revision is not None:
                try:
                    self._check_output_revision(output_revision)
                except Exception as stale_exc:
                    self._failed_for_generation.emit(generation, path, str(stale_exc))
                    return
            request = (path, index, linear_float, cutout, sequence_fps,
                       cutout_linear, profile_id, display_transform, input_range,
                       output_revision, generation)
            exact_count = getattr(source, "exact_count", None) if source is not None else None
            if exact_count is not None:
                self._resolve_count_failure(request, str(exc), exact_count)
            elif source is not None:
                with self._cond:
                    if generation == self._generation:
                        self._pending_count_failures[generation] = (request, str(exc))
                # Close the race where counting finished between the first
                # exact_count read and insertion into pending failures.
                exact_count = getattr(source, "exact_count", None)
                scan_finished = getattr(source, "count_scan_finished", False)
                if exact_count is not None or scan_finished:
                    self._on_exact_count(path, generation, exact_count)
            else:
                self._failed_for_generation.emit(generation, path, str(exc))
        finally:
            with self._active_lock:
                if self._active_generation == generation:
                    self._active_source = None
                    self._active_generation = None

    def _on_exact_count(self, path: str, generation: int, count: int | None) -> None:
        with self._cond:
            if generation != self._generation or self._shutdown_event.is_set():
                return
            if count is not None:
                self._count_for_generation.emit(generation, path, count)
            pending = self._pending_count_failures.pop(generation, None)
            if pending is None:
                return
            request, message = pending
            self._queue_count_resolution(request, message, count)

    def _resolve_count_failure(self, request: tuple, message: str, count: int | None) -> None:
        with self._cond:
            if request[-1] != self._generation or self._shutdown_event.is_set():
                return
            self._queue_count_resolution(request, message, count)

    def _queue_count_resolution(self, request: tuple, message: str, count: int | None) -> None:
        if len(request) == 10:  # tolerate older queued/test request snapshots
            (path, index, linear_float, cutout, sequence_fps, cutout_linear,
             profile_id, display_transform, input_range, generation) = request
            output_revision = None
        else:
            (path, index, linear_float, cutout, sequence_fps, cutout_linear,
             profile_id, display_transform, input_range, output_revision, generation) = request
        if count is not None and count > 0 and index >= count:
            self._request = (path, count - 1, linear_float, cutout, sequence_fps,
                             cutout_linear, profile_id, display_transform, input_range,
                             output_revision,
                             generation)
            self._cond.notify()
        else:
            self._failed_for_generation.emit(generation, path, message)

    def _deliver_loaded(self, generation: int, path: str, index: int, count: int,
                        fps: float, image: QImage) -> None:
        if not self._is_stale(generation):
            request = self._latest_request
            if request is not None and request[-1] == generation:
                try:
                    self._check_output_revision(self._request_revision(request))
                except Exception as exc:
                    self.failed.emit(path, str(exc))
                    return
            exact = self._delivered_exact_count
            if exact is not None and exact[:2] == (generation, path):
                count = exact[2]
                if index >= count:
                    # Do not relabel a previously decoded image as another frame.
                    # Request the actual last frame using this generation's settings.
                    with self._cond:
                        request = self._latest_request
                        if request is not None and request[-1] == generation:
                            self._queue_count_resolution(request[:1] + (index,) + request[2:],
                                                         "Frame exceeds corrected count", count)
                    return
            self.loaded.emit(path, index, count, fps, image)

    def _deliver_failed(self, generation: int, path: str, message: str) -> None:
        if not self._is_stale(generation):
            request = self._latest_request
            if request is not None and request[-1] == generation:
                try:
                    self._check_output_revision(self._request_revision(request))
                except Exception as exc:
                    message = str(exc)
            self.failed.emit(path, message)

    def _deliver_count(self, generation: int, path: str, count: int) -> None:
        if not self._is_stale(generation):
            request = self._latest_request
            if request is not None and request[-1] == generation:
                try:
                    self._check_output_revision(self._request_revision(request))
                except Exception:
                    return
            self._delivered_exact_count = generation, path, count
            self.count_corrected.emit(path, count)

    @staticmethod
    def _request_revision(request: tuple) -> tuple[str, str, str, str] | None:
        return request[-2] if len(request) > 10 else None

    @staticmethod
    def _check_output_revision(revision: tuple[str, str, str, str] | None) -> None:
        if revision is None:
            return
        root, clip_name, key, txid = revision
        validate_output_revision(Path(root), clip_name, key, txid)

    def _is_stale(self, generation: int) -> bool:
        with self._cond:
            return self._shutdown_event.is_set() or generation != self._generation
