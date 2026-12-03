"""Local, bounded float32 RGBA transport. No pickle, commands, or file paths.

All values are little-endian. Rows run top to bottom and RGB is straight.
Request v2 (44 bytes, magic CK2REQ02): width/u32, height/u32, channels/u32 (=4),
flags/u32 (bit0 LINEAR, bit1 LOW_MEMORY), despill/f32 (0..1), payload_bytes/u32,
model_scale/f32 (0.25..1.0), despill_color/u32 (0 auto, 1 green, 2 blue),
despill_method/u32 (0 average, 1 max, 2 min), then RGBA float32 pixels.
Request v1 (32 bytes, magic CK2REQ01) stops after payload_bytes. It keeps its
old meaning: model_scale 1.0, green/average despill, low-memory mode, and only
the LINEAR flag.
Request v3 (52 bytes, magic CK2REQ03) is sent only for temporal requests: the
v2 fields, then frame_count/u32 (1..9) and centre/u32 (< frame_count).
payload_bytes is the size of ONE frame (a u32 cannot hold nine large frames);
frame_count frames of identical width/height/format follow, centre included,
in time order. Each frame obeys the per-frame limit below and
frame_count*width*height may not exceed MAX_TOTAL_PIXELS.
Response: magic[8], status/u32, payload_bytes/u32, then pixels or UTF-8 error.
Frames are limited to 8192 per side and 8192*8192 pixels (1 GiB of payload,
which fits the u32 length field).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import socket
import select
import stat
import struct
import sys
from dataclasses import dataclass
from functools import lru_cache

REQUEST_V1 = struct.Struct("<8sIIIIfI")
REQUEST_V2 = struct.Struct("<8sIIIIfIfII")
REQUEST_V3 = struct.Struct("<8sIIIIfIfIIII")
REQUEST = REQUEST_V2
RESPONSE = struct.Struct("<8sII")
REQUEST_MAGIC_V1 = b"CK2REQ01"
REQUEST_MAGIC_V2 = b"CK2REQ02"
REQUEST_MAGIC_V3 = b"CK2REQ03"
REQUEST_MAGIC = REQUEST_MAGIC_V2
MAX_FRAMES = 9
MAX_TOTAL_PIXELS = MAX_FRAMES * 4096 * 4096
RESPONSE_MAGIC = b"CK2RES01"
MAX_SIDE = 8192
MAX_PIXELS = MAX_SIDE * MAX_SIDE
BYTES_PER_PIXEL = 16
assert MAX_PIXELS * BYTES_PER_PIXEL < 2 ** 32  # payload size fits in u32
MAX_ERROR = 16384
LINEAR = 1
LOW_MEMORY = 2
MIN_SCALE, MAX_SCALE = 0.25, 1.0
COLOR_CODES = ("auto", "green", "blue")
METHOD_CODES = ("average", "max", "min")
MAX_SOCKET_PATH_BYTES = 103 if sys.platform == "darwin" else 107


@lru_cache(maxsize=1)
def _getpeereid():
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.getpeereid
    function.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint))
    function.restype = ctypes.c_int
    return function


def peer_uid(sock: socket.socket) -> int:
    """Authenticate the connected local peer using OS credentials, fail closed."""
    if sys.platform == "darwin":
        import ctypes
        uid, gid = ctypes.c_uint(), ctypes.c_uint()
        if _getpeereid()(sock.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return uid.value
    if sys.platform.startswith("linux"):
        _, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        return uid
    raise RuntimeError("The OFX worker supports Linux and macOS only")


def default_socket() -> Path:
    # Same default as the C++ client, independent of environment inheritance.
    return Path(f"/tmp/corridorkey-{os.getuid()}/engine.sock")


def private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"Socket directory must be owned by you with mode 0700: {path}")


def receive(sock: socket.socket, count: int) -> bytes:
    data = bytearray(count)
    view = memoryview(data)
    offset = 0
    while offset < count:
        n = sock.recv_into(view[offset:])
        if not n:
            raise ConnectionError("Peer disconnected before the frame was complete")
        offset += n
    return data


@dataclass(frozen=True)
class Request:
    width: int
    height: int
    linear: bool
    low_memory: bool
    despill: float
    payload_bytes: int
    model_scale: float = 1.0
    color: str = "green"
    method: str = "average"
    frames: int = 1    # v3 only: frames in the temporal window (centre included)
    centre: int = 0    # v3 only: index of the frame to key

    @property
    def temporal(self) -> bool:
        return self.frames > 1


def read_request_header(sock: socket.socket) -> bytes:
    """Read a complete v1, v2 or v3 header, choosing the length from the magic."""
    magic = receive(sock, 8)
    if magic == REQUEST_MAGIC_V3:
        size = REQUEST_V3.size
    elif magic == REQUEST_MAGIC_V2:
        size = REQUEST_V2.size
    elif magic == REQUEST_MAGIC_V1:
        size = REQUEST_V1.size
    else:
        raise ValueError("Unsupported CorridorKey protocol or pixel format")
    return bytes(magic) + bytes(receive(sock, size - 8))


def parse_request(header: bytes) -> Request:
    magic = bytes(header[:8])
    frames, centre = 1, 0
    if magic in (REQUEST_MAGIC_V2, REQUEST_MAGIC_V3) and len(header) == (
            REQUEST_V3.size if magic == REQUEST_MAGIC_V3 else REQUEST_V2.size):
        if magic == REQUEST_MAGIC_V3:
            (_, width, height, channels, flags, despill, size,
             scale, color, method, frames, centre) = REQUEST_V3.unpack(header)
            if not 1 <= frames <= MAX_FRAMES or centre >= frames:
                raise ValueError(
                    f"Temporal window must have 1..{MAX_FRAMES} frames and a centre inside it")
        else:
            (_, width, height, channels, flags, despill, size,
             scale, color, method) = REQUEST_V2.unpack(header)
        allowed = LINEAR | LOW_MEMORY
        if color >= len(COLOR_CODES) or method >= len(METHOD_CODES):
            raise ValueError("Unsupported despill colour or method")
        if not math.isfinite(scale) or not MIN_SCALE <= scale <= MAX_SCALE:
            raise ValueError("Internal resolution scale must be between 0.25 and 1.0")
        color_name, method_name = COLOR_CODES[color], METHOD_CODES[method]
    elif magic == REQUEST_MAGIC_V1 and len(header) == REQUEST_V1.size:
        _, width, height, channels, flags, despill, size = REQUEST_V1.unpack(header)
        allowed = LINEAR
        scale, color_name, method_name = 1.0, "green", "average"
    else:
        raise ValueError("Unsupported CorridorKey protocol or pixel format")
    if channels != 4 or flags & ~allowed:
        raise ValueError("Unsupported CorridorKey protocol or pixel format")
    if magic == REQUEST_MAGIC_V1:
        flags |= LOW_MEMORY  # v1 always ran in low-memory mode
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE and width * height <= MAX_PIXELS):
        raise ValueError("Frame exceeds the supported limit of 8192 per side / 67 megapixels")
    if size != width * height * BYTES_PER_PIXEL:
        raise ValueError("Invalid RGBA payload length")
    if not math.isfinite(despill) or not 0 <= despill <= 1:
        raise ValueError("Despill must be between zero and one")
    if frames * width * height > MAX_TOTAL_PIXELS:
        raise ValueError(
            f"Temporal window exceeds the supported limit of {MAX_TOTAL_PIXELS} total pixels "
            f"({frames} frames of {width}x{height}); use fewer frames or a smaller frame")
    return Request(width, height, bool(flags & LINEAR), bool(flags & LOW_MEMORY),
                   despill, size, scale, color_name, method_name, frames, centre)


def send_error(sock: socket.socket, error: Exception) -> None:
    payload = str(error).encode("utf-8", "replace")[:MAX_ERROR]
    sock.sendall(RESPONSE.pack(RESPONSE_MAGIC, 1, len(payload)) + payload)


def disconnected(sock: socket.socket) -> bool:
    """Detect OFX cancellation without consuming request data or waiting."""
    try:
        readable, _, errors = select.select([sock], [], [sock], 0)
        if errors:
            return True
        if readable:
            # EOF is readable on both Darwin and Linux. Never consume bytes;
            # only this worker thread reads the connection.
            return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except BlockingIOError:
        return False
    except OSError:
        return True
    return False
