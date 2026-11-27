"""Single-frame key through the persistent OFX worker, off the UI thread.

The GUI process must stay torch-free: this talks to ``python -m ofx.worker``
over its private Unix socket using the pure-Python ``ofx.protocol`` helpers.
"""
from __future__ import annotations

import os
import socket
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QImage

from ofx import protocol

CONNECT_TIMEOUT = 5.0
IO_TIMEOUT = 900.0  # first frame may load the model; cancel closes the socket


def qimage_to_float_rgba(image: QImage) -> np.ndarray:
    """An 8-bit display image as float32 RGBA (straight, sRGB 0..1, alpha 1)."""
    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h, stride = rgb.width(), rgb.height(), rgb.bytesPerLine()
    raw = np.frombuffer(rgb.constBits(), dtype=np.uint8, count=stride * h)
    pixels = raw.reshape(h, stride)[:, :w * 3].reshape(h, w, 3)
    out = np.ones((h, w, 4), dtype=np.float32)
    out[:, :, :3] = pixels.astype(np.float32) / 255.0
    return out


def composite_over_checker(rgba: np.ndarray) -> QImage:
    """Straight-alpha sRGB-coded RGBA float over the viewer's checker."""
    from .frames import to_cutout_checker8  # lazy: keeps this module light
    bgra = np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]], dtype=np.float32)
    bgr = to_cutout_checker8(bgra, linear=False, source_transfer="srgb", display_transform=False)
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def build_header(width: int, height: int, linear: bool, low_memory: bool, despill: float,
                 model_scale: float, color: str, method: str) -> bytes:
    flags = (protocol.LINEAR if linear else 0) | (protocol.LOW_MEMORY if low_memory else 0)
    return protocol.REQUEST_V2.pack(
        protocol.REQUEST_MAGIC_V2, width, height, 4, flags, float(despill),
        width * height * protocol.BYTES_PER_PIXEL, float(model_scale),
        protocol.COLOR_CODES.index(color), protocol.METHOD_CODES.index(method))


class _Job(QThread):
    done = Signal(int, object)   # generation, ndarray
    error = Signal(int, str)

    def __init__(self, generation: int, header: bytes, pixels: np.ndarray, parent=None):
        super().__init__(parent)
        self.generation = generation
        self._header, self._pixels = header, pixels
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._width, self._height = pixels.shape[1], pixels.shape[0]

    def cancel(self) -> None:
        self._cancelled.set()
        with self._lock:
            sock = self._sock
        if sock is not None:
            # Closing makes the worker drop the frame (protocol.disconnected).
            for call in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close):
                try:
                    call()
                except OSError:
                    pass

    def run(self) -> None:
        try:
            result = self._exchange()
        except Exception as exc:
            if not self._cancelled.is_set():
                self.error.emit(self.generation, str(exc) or exc.__class__.__name__)
            return
        if not self._cancelled.is_set():
            self.done.emit(self.generation, result)

    def _send_all(self, sock: socket.socket, data) -> None:
        view, deadline = memoryview(data).cast("B"), time.monotonic() + IO_TIMEOUT
        while len(view):
            self._check(deadline)
            try:
                view = view[sock.send(view):]
            except socket.timeout:
                continue

    def _recv_exact(self, sock: socket.socket, count: int) -> bytearray:
        data = bytearray(count)
        view, offset, deadline = memoryview(data), 0, time.monotonic() + IO_TIMEOUT
        while offset < count:
            self._check(deadline)
            try:
                n = sock.recv_into(view[offset:])
            except socket.timeout:
                continue
            if not n:
                raise ConnectionError("The OFX engine disconnected before the frame was complete")
            offset += n
        return data

    def _check(self, deadline: float) -> None:
        # Short socket timeouts: shutdown() from another thread does not wake
        # a blocked poll on every platform, so cancellation is polled.
        if self._cancelled.is_set():
            raise ConnectionError("cancelled")
        if time.monotonic() > deadline:
            raise TimeoutError("The OFX engine did not answer in time")

    def _exchange(self) -> np.ndarray:
        path = protocol.default_socket()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        with self._lock:
            self._sock = sock
        if self._cancelled.is_set():
            sock.close()
            raise ConnectionError("cancelled")
        try:
            sock.settimeout(CONNECT_TIMEOUT)
            try:
                sock.connect(str(path))
            except OSError as exc:
                raise ConnectionError(f"Cannot reach the OFX engine ({exc.strerror or exc})") from exc
            if protocol.peer_uid(sock) != os.getuid():
                raise PermissionError("The OFX engine socket belongs to another user")
            sock.settimeout(0.2)
            self._send_all(sock, self._header)
            self._send_all(sock, self._pixels)
            magic, status, size = protocol.RESPONSE.unpack(
                self._recv_exact(sock, protocol.RESPONSE.size))
            if magic != protocol.RESPONSE_MAGIC:
                raise ValueError("Unexpected reply from the OFX engine")
            if status != 0:
                if size > protocol.MAX_ERROR:
                    raise ValueError("Oversized error reply from the OFX engine")
                raise RuntimeError(bytes(self._recv_exact(sock, size)).decode("utf-8", "replace")
                                   or "The OFX engine reported an error")
            if size != self._width * self._height * protocol.BYTES_PER_PIXEL:
                raise ValueError("The OFX engine returned an unexpected frame size")
            data = self._recv_exact(sock, size)
            return np.frombuffer(data, dtype="<f4").reshape(self._height, self._width, 4).copy()
        finally:
            try:
                sock.close()
            except OSError:
                pass


class LivePreviewClient(QObject):
    """Keys one frame at a time; a newer request cancels the older one."""

    finished = Signal(object)   # np.ndarray (h, w, 4) float32, straight RGB
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._generation = 0
        self._jobs: set[_Job] = set()

    def busy(self) -> bool:
        return any(not job._cancelled.is_set() and job.generation == self._generation
                   for job in self._jobs)

    def request(self, rgba: np.ndarray, *, linear: bool = False, despill: float = 1.0,
                despill_color: str = "auto", despill_method: str = "average",
                model_scale: float = 1.0, low_memory: bool = False) -> None:
        pixels = np.ascontiguousarray(rgba, dtype="<f4")
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            self.failed.emit("Preview needs an RGBA frame")
            return
        height, width = pixels.shape[:2]
        if not (1 <= width <= protocol.MAX_SIDE and 1 <= height <= protocol.MAX_SIDE
                and width * height <= protocol.MAX_PIXELS):
            self.failed.emit("Frame exceeds the engine limit of 8192 per side")
            return
        try:
            scale = min(protocol.MAX_SCALE, max(protocol.MIN_SCALE, float(model_scale)))
            header = build_header(width, height, linear, low_memory,
                                  min(1.0, max(0.0, float(despill))), scale,
                                  despill_color if despill_color in protocol.COLOR_CODES else "auto",
                                  despill_method if despill_method in protocol.METHOD_CODES else "average")
        except (TypeError, ValueError) as exc:
            self.failed.emit(f"Invalid preview settings: {exc}")
            return
        self.cancel()
        self._generation += 1
        job = _Job(self._generation, header, pixels)
        job.done.connect(self._on_done)
        job.error.connect(self._on_error)
        job.finished.connect(lambda j=job: self._reap(j))
        self._jobs.add(job)
        job.start()

    def cancel(self) -> None:
        """Drop the pending request (closes its socket) and ignore its result."""
        self._generation += 1
        for job in list(self._jobs):
            job.cancel()

    def shutdown(self) -> None:
        self.cancel()
        for job in list(self._jobs):
            job.wait(3000)

    def _reap(self, job: _Job) -> None:
        job.wait()   # runs on the UI thread after the worker finished; safe to drop
        self._jobs.discard(job)

    def _on_done(self, generation: int, result) -> None:
        if generation == self._generation:
            self.finished.emit(result)

    def _on_error(self, generation: int, message: str) -> None:
        if generation == self._generation:
            self.failed.emit(message)
