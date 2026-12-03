"""Job settings and the infer.py command line they turn into.

The command matches what the terminal wizard (run_interactive.py) assembles,
plus the infer.py switches the wizard leaves at their defaults.
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from run_interactive import DEFAULT_TEMP_DIR

from .clips import HINT_FIRST_FRAME, HINT_VIDEO, Clip, frame_files

ROOT = Path(__file__).resolve().parents[1]
INFER = ROOT / "infer.py"
ALL_OUTPUTS = ("alpha", "fg", "cutout", "checker")
# Hardcoded: corridorkey.despill imports torch and the GUI process must not.
DESPILL_COLORS = ("auto", "green", "blue")
DESPILL_METHODS = ("average", "max", "min")
MODEL_SCALE_PRESETS = ((1.0, "Full"), (0.6667, "Two thirds (upscaled)"), (0.5, "Half (upscaled)"))
MODEL_SCALE_RANGE = (0.25, 1.0)
# App-level fields: shared by every clip, never stored per clip.
GLOBAL_FIELDS = ("temp_dir", "output_parent", "keep_takes")
MAX_KEEP_TAKES = 10
MAX_FRAME = 2**31 - 1


@dataclass
class JobSettings:
    outputs: list[str] = field(default_factory=lambda: list(ALL_OUTPUTS))
    output_format: str = "video"     # video | prores | exr
    preview_format: str = "video"    # video | match (checker output only)
    exr_dtype: str = "half"          # half | float
    cutout_linear: bool = False
    color_output: str = "processed_working"
    input_range: str = "auto"
    display_mapping: str = "opendrt_base"
    mapping_output: str = "sdr"  # off | sdr (preview and optional video outputs)
    despill_strength: float = 0.5
    despill_color: str = "auto"      # auto | green | blue
    despill_method: str = "average"  # average | max | min
    cutout_premultiplied: bool = False
    model_scale: float = 1.0         # internal resolution, 0.25..1.0
    hint_quality: float = 0.75
    carry_hint: bool = True
    carry_hint_quality: float = 0.95
    frame_colour: str = "auto"       # auto (EXR linear, PNG/JPG sRGB) | linear | srgb
    frame_dir_fps: float = 24.0
    auto_vram: bool = True
    low_vram: bool = False
    hann_chunk: int = 48
    hann_stride: int = 24
    temp_dir: str = DEFAULT_TEMP_DIR
    num_frames: int = 0              # 0 = every frame
    start_mode: str = "begin"        # begin | middle | random_middle
    output_parent: str = ""          # "" = out_<clip> next to each clip
    keep_takes: int = 3              # previous renders kept per clip (app-level, 0 = off)

    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self) -> "JobSettings":
        return replace(self, outputs=list(self.outputs))

    @classmethod
    def from_dict(cls, data: dict) -> "JobSettings":
        names = {f.name for f in fields(cls)}
        data = dict(data)
        # Persisted settings from older versions used "all" to bake mapping
        # into EXR. The safe equivalent is the current video-only "sdr" mode.
        if data.get("mapping_output") == "all":
            data["mapping_output"] = "sdr"
        try:
            return cls(**{k: v for k, v in data.items() if k in names})
        except TypeError:
            return cls()


def frames_are_linear(clip: Clip, settings: JobSettings) -> bool:
    if settings.frame_colour != "auto":
        return settings.frame_colour == "linear"
    files = frame_files(clip.source)
    return bool(files) and files[0].suffix.lower() == ".exr"


def infer_args(clip: Clip, s: JobSettings, output_dir: Path) -> list[str]:
    args = [str(INFER), "--input", str(clip.source), "--output_dir", str(output_dir)]
    if clip.input_color_space != "legacy":
        args += ["--input_color_space", clip.input_color_space]
        mapping_output = "sdr" if s.mapping_output == "all" else s.mapping_output
        args += ["--display_mapping", s.display_mapping, "--mapping_output", mapping_output]
    if s.color_output != "processed_working":
        args += ["--color_output", s.color_output]
    if clip.input_color_space != "legacy" and s.input_range != "auto" and not clip.is_frames:
        args += ["--input_range", s.input_range]
    if clip.hint_path is not None and clip.hint_kind == HINT_FIRST_FRAME:
        args += ["--hint_first_frame", str(clip.hint_path)]
    elif clip.hint_path is not None and clip.hint_kind == HINT_VIDEO:
        args += ["--hint_video", str(clip.hint_path)]
    args += ["--hint_quality", f"{s.hint_quality:g}"]
    if s.carry_hint:
        args += ["--carry_hint_quality", f"{s.carry_hint_quality:g}"]
    else:
        args.append("--no_carry_hint")
    output_format = s.output_format
    args += ["--outputs", *s.outputs, "--output_format", output_format]
    args += ["--preview_format", s.preview_format]
    if output_format == "exr":
        args += ["--exr_dtype", "float" if s.color_output == "source_rgb" else s.exr_dtype]
    elif s.cutout_linear:
        args.append("--video_rgb_linear")
    args += ["--despill_strength", f"{s.despill_strength:g}"]
    if s.despill_color != "auto":
        args += ["--despill_color", s.despill_color]
    if s.despill_method != "average":
        args += ["--despill_method", s.despill_method]
    if s.cutout_premultiplied:
        args.append("--cutout_premultiplied")
    if abs(s.model_scale - 1.0) > 1e-6:
        args += ["--model_scale", f"{s.model_scale:g}"]
    if clip.is_frames:
        args += ["--frame_dir_fps", f"{s.frame_dir_fps:g}"]
        if frames_are_linear(clip, s) and clip.input_color_space == "legacy":
            args.append("--frame_dir_linear")
    # With no memory flags, infer.py sizes the windows from free GPU memory.
    if not s.auto_vram:
        if s.low_vram:
            args.append("--low_vram")
        args += ["--hann_chunk", str(s.hann_chunk), "--hann_stride", str(s.hann_stride)]
    args += ["--temp_dir", s.temp_dir]
    if s.keep_takes > 0:
        args += ["--keep_takes", str(min(int(s.keep_takes), 50))]
    in_frame, out_frame = getattr(clip, "in_frame", None), getattr(clip, "out_frame", None)
    error = frame_range_error(in_frame, out_frame)
    if error:
        raise ValueError(error)
    if in_frame is not None or out_frame is not None:
        # The clip's own In/Out replaces the global quick-test range.
        args += ["--start_frame", str(in_frame or 0)]
        if out_frame is not None:
            args += ["--num_frames", str(out_frame - (in_frame or 0) + 1)]
    elif s.num_frames > 0:
        args += ["--num_frames", str(s.num_frames), "--start_mode", s.start_mode]
    hint_frame = getattr(clip, "hint_frame", None)
    if (hint_frame is not None and clip.hint_path is not None
            and clip.hint_kind == HINT_FIRST_FRAME):
        error = hint_frame_error(hint_frame)
        if error:
            raise ValueError(error)
        if in_frame is not None or out_frame is not None:
            first = in_frame or 0
            last = out_frame
        elif s.num_frames > 0:
            if s.start_mode != "begin":
                raise ValueError(
                    "Set In/Out on the clip to use a hint frame with a "
                    f"'{s.start_mode}' quick-test range")
            first, last = 0, s.num_frames - 1
        else:
            first, last = 0, None
        if hint_frame < first or (last is not None and hint_frame > last):
            raise ValueError(
                f"Hint frame {hint_frame + 1} is outside the rendered range "
                f"(frames {first + 1}-{'end' if last is None else last + 1})")
        args += ["--hint_frame", str(hint_frame)]
    return args


def python_exe() -> str:
    """The venv's console interpreter. infer.py streams its progress on stdout,
    so it runs under python.exe even when the UI was started with pythonw.exe."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").is_file():
        return str(exe.with_name("python.exe"))
    return str(exe)


def command_line(argv: list[str]) -> str:
    return subprocess.list2cmdline(argv)


def resolve_settings(clip_settings: JobSettings | None, defaults: JobSettings) -> JobSettings:
    """The settings a clip runs with: its own, plus the app-level fields."""
    base = clip_settings if clip_settings is not None else defaults
    return replace(base, outputs=list(base.outputs),
                   **{name: getattr(defaults, name) for name in GLOBAL_FIELDS})


def frame_range_error(in_frame, out_frame) -> str:
    """Why an In/Out pair is unusable, or "" when it is fine (None = open end)."""
    for name, value in (("In", in_frame), ("Out", out_frame)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{name} frame must be an integer"
        if not 0 <= value <= MAX_FRAME:
            return f"{name} frame must be between 0 and {MAX_FRAME}"
    if in_frame is not None and out_frame is not None and out_frame < in_frame:
        return f"Out frame {out_frame} is before In frame {in_frame}"
    return ""


def hint_frame_error(value) -> str:
    """Why a hint frame is unusable, or "" when it is fine (None = first frame)."""
    if value is None:
        return ""
    if isinstance(value, bool) or not isinstance(value, int):
        return "Hint frame must be an integer"
    if not 0 <= value <= MAX_FRAME:
        return f"Hint frame must be between 0 and {MAX_FRAME}"
    return ""


def settings_summary(s: JobSettings) -> str:
    """A compact one-line description for tooltips: format and internal resolution."""
    fmt = {"video": "H.264", "prores": "ProRes", "exr": "EXR"}.get(s.output_format, s.output_format)
    parts = [fmt]
    if s.model_scale < 0.999:
        parts.append(f"{s.model_scale:.2f}x res")
    return " · ".join(parts)
