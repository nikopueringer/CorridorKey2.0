"""Durable snapshots for the GUI queue.

Queue sessions remember user choices and completed/failed work between launches.
They deliberately do not contain frame checkpoints or resume a running job: an
interrupted job is queued again and starts from its first frame when the user
chooses to run it.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import QLockFile, QStandardPaths

from .clips import Clip, DONE, FAILED, QUEUED, RUNNING, STOPPED
from .command import (
    DESPILL_COLORS, DESPILL_METHODS, GLOBAL_FIELDS, MODEL_SCALE_RANGE, JobSettings, frame_range_error, hint_frame_error,
)


SESSION_VERSION = 1
QUEUE_FILE_FORMAT = "corridorkey-queue"
_CLIP_FIELDS = (
    "path", "source", "is_frames", "hint_kind", "hint_path",
    "input_color_space", "status", "progress", "detail",
    "timing_summary", "output_dir",
)
_CLIP_STATUSES = {QUEUED, RUNNING, DONE, FAILED, STOPPED}


class SessionError(RuntimeError):
    """Base error for queue-session access and validation."""


class SessionLockedError(SessionError):
    """Another GUI process owns this queue session."""


class SessionLoadError(SessionError):
    """The saved session is invalid and was left untouched."""


class SessionSaveError(SessionError):
    """The snapshot could not be saved safely."""


@dataclass
class SessionState:
    clips: list[Clip] = field(default_factory=list)
    settings: JobSettings = field(default_factory=JobSettings)
    selected_sources: list[str] = field(default_factory=list)
    active_job: dict[str, Any] | None = None


def default_session_path() -> Path:
    location = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    if not location:
        raise SessionError("Qt did not provide an application data location for the queue session.")
    return Path(location) / "queue.json"


def _path_value(value: Any, field_name: str, *, optional: bool = False) -> Path | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"clip {field_name} must be a non-empty path string")
    return Path(value)


def _clip_from_dict(data: Any) -> Clip:
    if not isinstance(data, dict):
        raise ValueError("each clip must be an object")
    missing = set(_CLIP_FIELDS) - data.keys()
    if missing:
        raise ValueError(f"clip is missing fields: {', '.join(sorted(missing))}")
    path = _path_value(data["path"], "path")
    source = _path_value(data["source"], "source")
    hint_path = _path_value(data["hint_path"], "hint_path", optional=True)
    output_dir = _path_value(data["output_dir"], "output_dir", optional=True)
    if not isinstance(data["is_frames"], bool):
        raise ValueError("clip is_frames must be boolean")
    for name in ("hint_kind", "input_color_space", "status", "detail", "timing_summary"):
        if not isinstance(data[name], str):
            raise ValueError(f"clip {name} must be a string")
    if data["status"] not in _CLIP_STATUSES:
        raise ValueError(f"unknown clip status: {data['status']!r}")
    progress = data["progress"]
    if isinstance(progress, bool) or not isinstance(progress, (int, float)):
        raise ValueError("clip progress must be a finite number between 0 and 1")
    progress = float(progress)
    if not math.isfinite(progress) or not 0.0 <= progress <= 1.0:
        raise ValueError("clip progress must be a finite number between 0 and 1")

    status = data["status"]
    detail = data["detail"]
    timing_summary = data["timing_summary"]
    if status == RUNNING:
        status = QUEUED
        progress = 0.0
        detail = "Interrupted while running; rerun starts from the first frame."
        timing_summary = ""
    elif status == STOPPED:
        status = QUEUED
        progress = 0.0
        detail = "Stopped before completion; select Run queue to restart from the first frame."
        timing_summary = ""

    in_frame, out_frame = data.get("in_frame"), data.get("out_frame")
    error = frame_range_error(in_frame, out_frame)
    if error:
        raise ValueError(error)
    hint_frame = data.get("hint_frame")
    error = hint_frame_error(hint_frame)
    if error:
        raise ValueError(error)
    clip_settings = None
    if data.get("settings") is not None:
        clip_settings = _settings_from_dict(data["settings"], "clip settings")

    return Clip(
        path=path,
        source=source,
        is_frames=data["is_frames"],
        hint_kind=data["hint_kind"],
        hint_path=hint_path,
        input_color_space=data["input_color_space"],
        status=status,
        progress=progress,
        detail=detail,
        timing_summary=timing_summary,
        output_dir=output_dir,
        settings=clip_settings,
        in_frame=in_frame,
        out_frame=out_frame,
        hint_frame=hint_frame,
    )


def _settings_from_dict(data: Any, what: str) -> JobSettings:
    """Build and validate JobSettings; keys from older/newer versions are ignored."""
    if not isinstance(data, dict):
        raise ValueError(f"{what} must be an object")
    data = dict(data)
    if data.get("mapping_output") == "all":
        data["mapping_output"] = "sdr"
    allowed = set(JobSettings.__dataclass_fields__)
    try:
        settings = JobSettings(**{k: v for k, v in data.items() if k in allowed})
        _validate_settings(settings)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {what}: {exc}") from exc
    return settings


def _state_to_payload(state: SessionState) -> dict[str, Any]:
    if not isinstance(state, SessionState):
        raise TypeError("state must be a SessionState")
    if not isinstance(state.settings, JobSettings):
        raise TypeError("state.settings must be JobSettings")
    _validate_settings(state.settings)
    if not isinstance(state.selected_sources, list) or any(
        not isinstance(item, str) for item in state.selected_sources
    ):
        raise ValueError("selected_sources must be a list of strings")
    if state.active_job is not None and not isinstance(state.active_job, dict):
        raise ValueError("active_job must be an object or null")
    if state.active_job is not None and any(not isinstance(k, str) for k in state.active_job):
        raise ValueError("active_job keys must be strings")
    active_job = state.active_job
    if active_job is not None:
        _validate_active_job(active_job)
        active_bytes = json.dumps(active_job, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(active_bytes) > 16 * 1024:
            raise ValueError("active_job exceeds the 16 KiB safety limit")
    clips: list[dict[str, Any]] = []
    for clip in state.clips:
        if not isinstance(clip, Clip):
            raise TypeError("state.clips must contain Clip objects")
        row: dict[str, Any] = {}
        for name in _CLIP_FIELDS:
            value = getattr(clip, name)
            row[name] = str(value) if isinstance(value, Path) else value
        if clip.settings is not None:
            if not isinstance(clip.settings, JobSettings):
                raise TypeError("clip.settings must be JobSettings or None")
            # temp_dir and output_parent are app-level: kept in the global block.
            row["settings"] = {k: v for k, v in clip.settings.to_dict().items()
                               if k not in GLOBAL_FIELDS}
        if clip.in_frame is not None:
            row["in_frame"] = clip.in_frame
        if clip.out_frame is not None:
            row["out_frame"] = clip.out_frame
        if clip.hint_frame is not None:
            row["hint_frame"] = clip.hint_frame
        # Preserve the exact live status in the file. It is normalized only
        # after a subsequent launch has acquired the session lock.
        _clip_from_dict(row)
        clips.append(row)
    payload = {
        "version": SESSION_VERSION,
        "clips": clips,
        "settings": state.settings.to_dict(),
        "selected_sources": list(state.selected_sources),
        "active_job": active_job,
    }
    # Ensure a custom setting cannot produce non-JSON values or NaN.
    json.dumps(payload, allow_nan=False)
    return payload


def _validate_active_job(value: dict) -> None:
    for key in ("token", "source", "output_dir"):
        if not isinstance(value.get(key), str) or not value[key]:
            raise ValueError(f"active_job {key} must be a non-empty string")


def _validate_settings(settings: JobSettings) -> None:
    defaults = JobSettings()
    for key, default in defaults.to_dict().items():
        value = getattr(settings, key)
        if isinstance(default, float):
            valid = type(value) in (int, float) and math.isfinite(value)
        else:
            valid = type(value) is type(default)
        if not valid:
            raise ValueError(f"invalid type or non-finite value for setting {key}")
    if not settings.outputs or any(value not in {"alpha", "fg", "cutout", "checker"}
                                   for value in settings.outputs):
        raise ValueError("invalid output selection")
    if settings.despill_color not in DESPILL_COLORS:
        raise ValueError(f"unsupported despill_color: {settings.despill_color!r}")
    if settings.despill_method not in DESPILL_METHODS:
        raise ValueError(f"unsupported despill_method: {settings.despill_method!r}")
    if not MODEL_SCALE_RANGE[0] <= settings.model_scale <= MODEL_SCALE_RANGE[1]:
        raise ValueError("model_scale must be between 0.25 and 1.0")
    for key, low, high in (("hann_chunk", 1, 400), ("hann_stride", 1, 400),
                           ("num_frames", 0, 2**31 - 1), ("frame_dir_fps", 1, 240)):
        if not low <= getattr(settings, key) <= high:
            raise ValueError(f"invalid range for setting {key}")


def _state_from_payload(payload: Any) -> SessionState:
    if not isinstance(payload, dict):
        raise ValueError("session root must be an object")
    version = payload.get("version")
    if type(version) is not int or version != SESSION_VERSION:
        raise ValueError(f"unsupported queue session version: {version!r}")
    if not isinstance(payload.get("clips"), list):
        raise ValueError("session clips must be an array")
    if not isinstance(payload.get("settings"), dict):
        raise ValueError("session settings must be an object")
    if not isinstance(payload.get("selected_sources"), list) or any(
        not isinstance(item, str) for item in payload["selected_sources"]
    ):
        raise ValueError("session selected_sources must be an array of strings")
    # Treat invalid setting values as a corrupt snapshot rather than silently
    # replacing the user's settings with defaults.
    settings = _settings_from_dict(payload["settings"], "job settings")
    try:
        clips = [_clip_from_dict(row) for row in payload["clips"]]
        for clip in clips:
            # Per-clip settings: older sessions had none, so every clip takes the
            # session defaults. App-level fields always come from the global block.
            base = clip.settings if clip.settings is not None else settings
            clip.settings = replace(base, outputs=list(base.outputs),
                                    **{name: getattr(settings, name) for name in GLOBAL_FIELDS})
        identities = [os.path.normcase(str(clip.source.resolve())) for clip in clips]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate queue sources")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid clip entry: {exc}") from exc
    active_job = payload.get("active_job")
    if active_job is not None:
        if not isinstance(active_job, dict) or any(not isinstance(k, str) for k in active_job):
            raise ValueError("session active_job must be an object or null")
        _validate_active_job(active_job)
        active_bytes = json.dumps(active_job, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(active_bytes) > 16 * 1024:
            raise ValueError("session active_job exceeds the 16 KiB safety limit")
    return SessionState(clips, settings, list(payload["selected_sources"]), active_job)


def atomic_write_json(path: str | os.PathLike[str], value: Any) -> None:
    """Durably replace *path* with JSON using a same-directory temp file.

    Exposed for the runner's small completion receipt, which shares the same
    crash-safe write primitive but is protected by the runner's job lease.
    """
    target = Path(path)
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        temp_path = Path(temp_name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
        temp_path = None
        if os.name != "nt":
            dir_fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except (OSError, TypeError, ValueError) as exc:
        raise SessionSaveError(f"Could not safely write JSON file {target}: {exc}") from exc
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass


def _queue_file_paths(payload: dict, base: Path) -> None:
    """Make paths independent of the app's working directory, including missing media."""
    def absolute(value):
        if not isinstance(value, str) or not value:
            return value
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else (base / path).resolve())

    clips = payload.get("clips")
    for clip in clips if isinstance(clips, list) else []:
        if isinstance(clip, dict):
            for key in ("path", "source", "hint_path", "output_dir"):
                if key in clip:
                    clip[key] = absolute(clip[key])
    if isinstance(payload.get("settings"), dict):
        for key in ("temp_dir", "output_parent"):
            if key in payload["settings"]:
                payload["settings"][key] = absolute(payload["settings"][key])
    if isinstance(payload.get("selected_sources"), list):
        payload["selected_sources"] = [absolute(value) for value in payload["selected_sources"]]


def _validate_queue_settings(settings: JobSettings) -> None:
    from corridorkey.display_mapping import PRESET_OPTIONS

    options = {
        "output_format": {"video", "prores", "exr"},
        "preview_format": {"video", "match"}, "exr_dtype": {"half", "float"},
        "color_output": {"processed_working", "processed_source", "source_rgb"},
        "input_range": {"auto", "full", "legal"},
        "display_mapping": {key for _, key in PRESET_OPTIONS},
        "mapping_output": {"off", "sdr"}, "frame_colour": {"auto", "linear", "srgb"},
        "start_mode": {"begin", "middle", "random_middle"},
        "despill_color": set(DESPILL_COLORS), "despill_method": set(DESPILL_METHODS),
    }
    for name, choices in options.items():
        if getattr(settings, name) not in choices:
            raise ValueError(f"unsupported {name}: {getattr(settings, name)!r}")
    for name in ("despill_strength", "hint_quality", "carry_hint_quality"):
        if not 0 <= getattr(settings, name) <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if settings.hann_stride > settings.hann_chunk:
        raise ValueError("hann_stride cannot exceed hann_chunk")
    if not isinstance(settings.keep_takes, int) or not 0 <= settings.keep_takes <= 50:
        raise ValueError("keep_takes must be between 0 and 50")
    if settings.num_frames > 1_000_000:
        raise ValueError("num_frames cannot exceed 1000000")


def _validate_queue_file(state: SessionState) -> None:
    """Reject edited values that widgets would silently replace or clamp."""
    from corridorkey.camera_color import PROFILES
    from .clips import HINT_NONE, HINT_FIRST_FRAME, HINT_VIDEO

    _validate_queue_settings(state.settings)
    for clip in state.clips:
        if clip.settings is not None:
            _validate_queue_settings(clip.settings)
    for clip in state.clips:
        if clip.input_color_space not in PROFILES:
            raise ValueError(f"unsupported camera profile: {clip.input_color_space!r}")
        if clip.hint_kind not in {HINT_NONE, HINT_FIRST_FRAME, HINT_VIDEO}:
            raise ValueError(f"unsupported hint kind: {clip.hint_kind!r}")


def export_queue_file(path: str | os.PathLike[str], state: SessionState) -> None:
    """Write readable UTF-8 JSON, without transferring live render ownership."""
    payload = _state_to_payload(replace(state, active_job=None))
    _queue_file_paths(payload, Path.cwd())
    normalized = _state_from_payload(payload)  # Running/stopped clips become pending.
    _validate_queue_file(normalized)
    payload = _state_to_payload(normalized)
    payload["format"] = QUEUE_FILE_FORMAT
    atomic_write_json(path, payload)


def load_queue_file(path: str | os.PathLike[str]) -> SessionState:
    """Read a user queue file without locking, changing it or adopting any job token."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or payload.get("format") not in (None, QUEUE_FILE_FORMAT):
            raise ValueError("not a CorridorKey queue file")
        payload["active_job"] = None
        _queue_file_paths(payload, path.resolve().parent)
        state = _state_from_payload(payload)
        _validate_queue_file(state)
        return state
    except (OSError, UnicodeError, TypeError, ValueError, RecursionError) as exc:
        raise SessionLoadError(f"Could not load queue file {path}: {exc}") from exc


class QueueSession:
    """Single-writer, atomically replaced queue snapshot.

    Call :meth:`acquire_lock` once when the GUI starts and keep this object
    alive until shutdown. A failed load blocks saving, so malformed or newer
    session data can never be silently overwritten by an older application.
    """

    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = Path(path) if path is not None else default_session_path()
        self._lock = QLockFile(str(self.path) + ".lock")
        self._lock.setStaleLockTime(0)
        self._locked = False
        self._load_failed = False

    def acquire_lock(self) -> None:
        if self._locked:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self._lock.tryLock(0):
            raise SessionLockedError(f"Queue session is already open in another application: {self.path}")
        self._locked = True

    def close(self) -> None:
        if self._locked:
            self._lock.unlock()
            self._locked = False

    def __enter__(self) -> "QueueSession":
        self.acquire_lock()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def load(self) -> SessionState:
        if not self._locked:
            raise SessionError("Acquire the queue-session lock before loading.")
        if not self.path.exists():
            self._load_failed = False
            return SessionState()
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            state = _state_from_payload(payload)
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            self._load_failed = True
            raise SessionLoadError(
                f"Could not load queue session {self.path}; original file was preserved: {exc}"
            ) from exc
        self._load_failed = False
        return state

    def save(self, state: SessionState) -> None:
        if not self._locked:
            raise SessionError("Acquire the queue-session lock before saving.")
        if self._load_failed:
            raise SessionSaveError(
                f"Refusing to overwrite an unreadable queue session: {self.path}. "
                "Move or remove the file explicitly, then reopen the application."
            )
        atomic_write_json(self.path, _state_to_payload(state))
