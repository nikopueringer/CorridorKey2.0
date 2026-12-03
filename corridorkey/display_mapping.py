"""Scene-linear preview rendering using the pinned OpenDRT CPU adapter.

OpenDRT's sRGB Display preset uses a 2.2 power encoding and bright surround;
map_scene_to_display returns those encoded pixels. For the app's IEC sRGB
display/writer contract, use map_scene_to_display_linear then encode once.
"""
from __future__ import annotations

import ctypes
import platform
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

SOURCE_SHA256 = "75f73562c4b93ea8e9827939a34b4232f169e73816a10261bfe208863b152026"
PRESETS = {"opendrt_base": 7, "opendrt_standard": 0, "opendrt_arriba": 1,
           "opendrt_sylvan": 2, "opendrt_colorful": 3, "opendrt_aery": 4,
           "opendrt_dystopic": 5, "opendrt_umbra": 6}
PRESET_OPTIONS = [("OpenDRT · " + key.removeprefix("opendrt_").title(), key)
                  for key in PRESETS] + [("Legacy clip", "legacy")]


def library_name() -> str:
    """Platform-tagged name, so Linux and macOS builds can share one checkout."""
    machine = platform.machine().lower() or "unknown"
    suffix = "dll" if sys.platform == "win32" else "so"
    return f"opendrt-{sys.platform}-{machine}.{suffix}"


def _candidates() -> list[Path]:
    build = Path(__file__).parent / "native/build"
    # The untagged name is the pre-tagging build location; keep loading it.
    return [build / library_name(), build / "opendrt.so"]


@lru_cache(maxsize=1)
def _library():
    errors = []
    lib = None
    for path in _candidates():
        if not path.exists():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            break
        except OSError as exc:  # e.g. a Linux build on a shared macOS checkout
            errors.append(f"{path.name}: {exc}")
    if lib is None:
        detail = f" ({'; '.join(errors)})" if errors else ""
        raise RuntimeError("OpenDRT preview is not built for this platform. Run "
                           "scripts/build_opendrt.py with the app's Python, or select "
                           f"Legacy clip in Display mapping.{detail}")
    lib.ck_opendrt_abi.restype = ctypes.c_int
    lib.ck_opendrt_source_sha256.restype = ctypes.c_char_p
    if lib.ck_opendrt_abi() != 2 or lib.ck_opendrt_source_sha256().decode() != SOURCE_SHA256:
        raise RuntimeError("OpenDRT preview library is outdated; rebuild it with scripts/build_opendrt.py.")
    lib.ck_opendrt_render.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.ck_opendrt_render.restype = ctypes.c_int
    return lib


def map_scene_to_display(rgb: np.ndarray, preset: str = "opendrt_base") -> np.ndarray:
    """Map signed scene-linear Rec.709 RGB to encoded SDR display RGB, no LUT.

    Original upstream look presets, 100 nit SDR display. Each look retains its
    upstream tone/white parameters. The source is never clamped or modified.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown OpenDRT preset: {preset}")
    source = np.asarray(rgb, dtype=np.float32)
    if source.ndim < 1 or source.shape[-1] != 3:
        raise ValueError("OpenDRT expects RGB pixels with 3 channels")
    source = np.ascontiguousarray(source)
    if not np.isfinite(source).all():
        raise ValueError("OpenDRT input contains non-finite RGB values")
    output = np.empty_like(source)
    if not source.size:
        return output
    status = _library().ck_opendrt_render(source.ctypes.data, output.ctypes.data,
                                         source.size // 3, PRESETS[preset])
    if status != 0:
        raise RuntimeError(f"OpenDRT preview failed (status {status})")
    if not np.isfinite(output).all():
        raise RuntimeError("OpenDRT produced non-finite display values")
    return output


def map_scene_to_display_linear(rgb: np.ndarray, preset: str) -> np.ndarray:
    """Original DRT appearance in display-linear Rec.709, ready for compositing.

    Remove upstream's power-2.2 display encoding before using an IEC sRGB
    viewer/writer. This is not an inverse of OpenDRT.
    """
    return np.power(map_scene_to_display(rgb, preset), np.float32(2.2))
