"""Pre-render GPU memory and disk estimates for queue clips, without torch.

Clip dimensions come from ffprobe (videos) or the first frame's header
(frame folders). Results are cached per source so selection changes stay cheap.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from corridorkey.estimates import estimate_render_requirements

from .clips import Clip, frame_files
from .command import JobSettings


@dataclass(frozen=True)
class ClipDims:
    height: int
    width: int
    frames: int | None
    fps: float


@lru_cache(maxsize=256)
def _video_dims(path: str, mtime_ns: int, size: int) -> ClipDims:
    del mtime_ns, size  # cache key only
    from corridorkey.media_probe import probe_video
    info = probe_video(path)
    return ClipDims(info.height, info.width, info.frame_count, info.fps or 24.0)


@lru_cache(maxsize=256)
def _frames_dims(folder: str, mtime_ns: int) -> ClipDims:
    del mtime_ns
    files = frame_files(Path(folder))
    if not files:
        raise ValueError("no frames found")
    first = files[0]
    if first.suffix.lower() == ".exr":
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        import cv2
        image = cv2.imread(str(first), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"cannot read {first.name}")
        height, width = image.shape[:2]
    else:
        from PySide6.QtGui import QImageReader
        size = QImageReader(str(first)).size()
        if not size.isValid():
            raise ValueError(f"cannot read {first.name}")
        height, width = size.height(), size.width()
    return ClipDims(int(height), int(width), len(files), 0.0)


def clip_dims(clip: Clip) -> ClipDims:
    stat = clip.source.stat()
    if clip.is_frames:
        return _frames_dims(str(clip.source), stat.st_mtime_ns)
    return _video_dims(str(clip.source), stat.st_mtime_ns, stat.st_size)


def frames_to_render(clip: Clip, settings: JobSettings, total: int | None) -> int | None:
    """Frame count the queue will process, following In/Out or the quick-test length."""
    if total is None:
        return None
    if clip.in_frame is not None or clip.out_frame is not None:
        start = clip.in_frame or 0
        end = clip.out_frame if clip.out_frame is not None else total - 1
        return max(0, min(end, total - 1) - start + 1)
    if settings.num_frames > 0:
        return min(settings.num_frames, total)
    return total


def clip_estimate(clip: Clip, settings: JobSettings) -> dict | None:
    """{"vram_gb", "disk_bytes", "frames", "window"} or None when unknown."""
    try:
        dims = clip_dims(clip)
    except (OSError, ValueError) as exc:
        del exc
        return None
    frames = frames_to_render(clip, settings, dims.frames)
    if not frames:
        return None
    manual = not settings.auto_vram
    window = settings.hann_chunk if manual else None
    fps = dims.fps or settings.frame_dir_fps
    result = estimate_render_requirements(
        dims.height, dims.width, frames, model_scale=settings.model_scale,
        outputs=tuple(settings.outputs), output_format=settings.output_format,
        exr_dtype="float" if settings.color_output == "source_rgb" else settings.exr_dtype,
        low_vram=manual and settings.low_vram, hann_chunk=window,
        preview_format=settings.preview_format, fps=fps)
    result["frames"] = frames
    result["window"] = window or (8 if manual and settings.low_vram else 24)
    return result


def format_bytes(value: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit not in ("B", "KB") else f"{value:.0f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def free_bytes(path: Path) -> int | None:
    """Free space on the volume that will hold ``path`` (nearest existing parent)."""
    probe = Path(path)
    while not probe.exists():
        if probe.parent == probe:
            return None
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def summary_text(estimate: dict | None, destination: Path | None, auto_vram: bool,
                 keep_takes: int = 0) -> str:
    if estimate is None:
        return "Estimate unavailable until the clip can be probed."
    window = "Auto window" if auto_vram else f"window {estimate['window']}"
    text = (f"≈ {estimate['vram_gb']:.1f} GB GPU memory ({window}) · "
            f"output ≈ {format_bytes(estimate['disk_bytes'])} · {estimate['frames']} frames")
    free = free_bytes(destination) if destination is not None else None
    if free is not None:
        text += f" · {format_bytes(free)} free"
        if estimate["disk_bytes"] > free:
            text += " — not enough disk space"
    if keep_takes > 0:
        text += f" (previous takes kept: {keep_takes})"
    return text


def disk_shortfalls(items: list[tuple[Path, int]]) -> list[tuple[Path, int, int]]:
    """Group (destination, bytes) by volume; return (example path, needed, free) short of space."""
    volumes: dict[object, list] = {}
    for destination, needed in items:
        probe = Path(destination)
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            device = os.stat(probe).st_dev
        except OSError:
            continue
        entry = volumes.setdefault(device, [probe, 0])
        entry[1] += needed
    short = []
    for probe, needed in volumes.values():
        free = free_bytes(probe)
        if free is not None and needed > free:
            short.append((probe, needed, free))
    return short
