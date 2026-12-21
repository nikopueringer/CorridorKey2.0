"""The guided launcher's extra questions (run_interactive.py): model, fit, respill colours, the automatic key, edits
of the user's matte, and new colours from the parts an earlier run saved. Every answer becomes infer.py (or
recolor.py) flags, so their checks still apply."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from . import registry as R
from .light import parse_respill_list
from .options import AUTO_SIZE_LIMIT, CK2_DEFAULT_FIT
from .outputs import COLOUR_OUTPUTS
from .hints import key_settings
from .settings_file import read_settings


@dataclass
class UI:
    choices: object       # run_interactive.prompt_choices(title, options, default)
    confirm: object       # prompt_confirm(text, default)
    ask: object           # prompt_input(text, default, validator)
    subheader: object     # print_subheader(title)


@dataclass
class LaunchChoice:
    entry: R.ModelEntry               # with auto_size: the architecture's 2048 entry (for its kind and defaults)
    fit: str | None
    respill: list = field(default_factory=lambda: ["auto"])
    save_parts: bool = False
    auto_size: bool = False           # --arch only: infer.py picks 1024 / 2048 from each clip's size

    @property
    def gf(self) -> bool:
        return self.entry.arch == "gf"

    @property
    def fork(self) -> bool:
        return self.entry.kind == "respill"

    def model_args(self) -> list[str]:
        args = ["--arch", self.entry.arch] if self.auto_size else ["--model", self.entry.id]
        if self.fork and not self.gf:
            args += ["--fit", self.fit]
        if self.respill != ["auto"]:
            args += ["--respill", *self.respill]
        if self.save_parts:
            args.append("--save_parts")
        return args


def missing_weights(entries) -> list:
    return [e for e in entries if not e.file.is_file()]


def check_weights(entries, per_clip: bool) -> None:
    """The chosen model's weight files, checked before the other questions rather than failing each clip after them.
    A missing file stops the launcher; with the size chosen per clip, a missing size only warns (the clips may not
    need it), unless every size is missing."""
    missing = missing_weights(entries)
    if not missing:
        return
    fork = [e.id for e in missing if e.kind == "respill"]
    how = (f"python scripts/download_weights.py --fork_models {' '.join(fork)}" if fork
           else "python scripts/download_weights.py")
    print(f"  Missing weights: {', '.join(str(e.file) for e in missing)}\n  Fetch them with: {how}")
    if not per_clip or len(missing) == len(entries):
        raise SystemExit(1)
    print("  Clips that need the missing size will fail; the others run.")


def ask_model(ui: UI) -> LaunchChoice:
    ui.subheader("Model")
    entries = R.load_registry()
    order = sorted(entries, key=lambda e: (e.kind != "respill", e.arch != "ck2", -(e.size or 0), not e.default, e.id))
    auto = [(a, name) for a, name in (("ck2", "CorridorKey 2"), ("gf", "GreenFormer"))   # only an architecture
            if any(e.arch == a and e.default and e.size == R.DEFAULT_SIZE for e in entries)]  # with a default
    rule = f"2048 if a clip's longer side is over {AUTO_SIZE_LIMIT} px, else 1024"
    labels = [f"{name}, size chosen per clip ({rule})" for _a, name in auto] + \
        [f"{e.id}: {e.description}" for e in order]
    pick = ui.choices("Select the model:", labels, default=1)
    auto_size = pick <= len(auto)
    if auto_size:
        arch = auto[pick - 1][0]
        entry = next(e for e in entries if e.arch == arch and e.default and e.size == R.DEFAULT_SIZE)
    else:
        entry = order[pick - len(auto) - 1]
    check_weights([e for e in entries if e.arch == entry.arch and e.default] if auto_size else [entry], auto_size)
    fit = None
    if entry.kind == "respill" and entry.arch == "ck2":
        size_text = "the model's trained size (1024 or 2048)" if auto_size else f"{entry.size}x{entry.size}"
        opts = [f"Square - resize each frame to {size_text}, as the model was trained, and back",
                "Native - each frame at its own size (upstream's behaviour)"]
        d = {"square": 1, "native": 2}.get(CK2_DEFAULT_FIT)
        if d is None:
            print("  (no default yet: choose one)")
        while True:
            pick = ui.choices("Select how frames are fitted to the model:", opts, default=d)
            if pick is not None:
                break
        fit = ("square", "native")[pick - 1]
    elif entry.arch == "gf":
        size_text = "1024 or 2048 square, per clip" if auto_size else f"{entry.size}x{entry.size}"
        print(f"  GreenFormer runs every frame at {size_text} (resized in linear light and back).")
    choice = LaunchChoice(entry, fit, auto_size=auto_size)
    if entry.kind == "respill":
        ui.subheader("Respill Colours")
        print("  One network pass gives the despilled foreground (auto) and any respill colour. Enter one or more,\n"
              "  separated by spaces: auto | black | grey | #rrggbb[@strength] | r,g,b | hsk:hue,sat,strength")
        choice.respill = _ask_colours(ui, default="auto")
        choice.save_parts = ui.confirm("Also save the N / G parts as EXR (for new colours later without the network: "
                                       "drop the clip here again)?", default=False)
    return choice


def fix_outputs(choice: LaunchChoice, outputs: list[str]) -> list[str]:
    """infer.py writes respill colours only as fg / cutout / checker: with colours other than auto, none of those
    outputs and no saved parts, fg is added (with a note) rather than building a command infer.py refuses."""
    colours = choice.fork and any(not r.auto for r in parse_respill_list(choice.respill))
    if colours and not set(outputs) & set(COLOUR_OUTPUTS) and not choice.save_parts:
        print("  The respill colours are written as fg, cutout or checker: adding fg to the outputs.")
        return outputs + ["fg"]
    return outputs


def _ask_colours(ui: UI, default: str | None, allow_auto: bool = True) -> list[str]:
    """The respill colours as infer.py / recolor.py arguments; prints what each means and any warning."""
    def val(v):
        if any(r.auto for r in parse_respill_list(v.split())) and not allow_auto:
            return None
        return v.split()
    colours = ui.ask("Respill colours", default=default, validator=val)
    if isinstance(colours, str):  # the default, returned unvalidated
        colours = colours.split()
    for r in parse_respill_list(colours):
        print(f"  {r.describe()}")
        for w in r.warnings():
            print(f"  [WARNING] {w}")
    return colours


# ---------------------------------------------------------------------------------- new colours from saved parts

_PARTS_N = "_parts_N_exr"
_FORMAT_TEXT = {"video": "video previews", "half": "EXR (half float)", "float": "EXR (full float)"}


@dataclass
class SavedParts:
    """The N / G parts an earlier infer.py --save_parts run wrote, and that run's <clip>_settings.txt."""
    prefix: str                       # <output folder>/<clip>: recolor.py's --parts
    settings: dict

    @property
    def clip(self) -> str:
        return os.path.basename(self.prefix)

    @property
    def folder(self) -> str:
        return os.path.dirname(self.prefix)

    @property
    def fps(self) -> str | None:
        return self.settings.get("FPS")

    def problem(self) -> str | None:
        """Why these parts cannot be recoloured (a part folder missing, or folders of different lengths), or None."""
        counts = {}
        for part in ("N", "G", "alpha"):
            d = Path(f"{self.prefix}_parts_{part}_exr")
            counts[part] = len(list(d.glob("*.exr"))) if d.is_dir() else 0
        if not all(counts.values()):
            return f"no {', '.join(k for k, v in counts.items() if not v)} frames (the run may have been interrupted)"
        if len(set(counts.values())) > 1:
            return f"the part folders differ in length ({', '.join(f'{k} {v}' for k, v in counts.items())})"
        return None

    @property
    def stale(self) -> bool:
        """A later run without --save_parts rewrote the folder's settings: the parts are older than its outputs."""
        return self.settings.get("Save Parts") == "False"

    def earlier(self) -> tuple[list[str], str, bool] | None:
        """The earlier run's colour outputs, format ('video', 'half' or 'float') and linear cutout; None if its
        settings file is missing or it wrote no fg / cutout / checker."""
        s = self.settings
        outs = [o for o in COLOUR_OUTPUTS if o in s.get("Outputs", "").replace(",", " ").split()]
        fmt = s.get("EXR Pixel Type") if s.get("Output Format") == "exr" else s.get("Output Format")
        if not outs or fmt not in _FORMAT_TEXT:
            return None
        return outs, fmt, s.get("Cutout Linear") == "True"


def parts_in(folder) -> list[SavedParts]:
    """The saved parts directly inside an output folder."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    prefixes = sorted(str(d)[:-len(_PARTS_N)] for d in folder.iterdir() if d.is_dir() and d.name.endswith(_PARTS_N))
    return [SavedParts(p, read_settings(p + "_settings.txt")) for p in prefixes]


def find_parts(input_path, clips) -> tuple[list[SavedParts], bool]:
    """Saved parts for what was dropped on the launcher, and whether it was an output folder itself. An output folder
    (or one of its _parts_ folders) gives its own parts; a clip, or each clip of a batch folder, the parts in its
    default output folder (out_<clip> next to it, where the launcher writes); a folder with no clips, the parts in
    the output folders inside it (the launcher's custom output folder holds one out_<clip> per clip)."""
    p = Path(input_path)
    if p.is_dir() and "_parts_" in p.name:
        p = p.parent
    own = parts_in(p)
    if own:
        return own, True
    found = []
    for clip in clips:
        clip = Path(clip)
        found += parts_in(clip.parent / f"out_{clip.stem}")
    if not clips and p.is_dir():
        inside = [sp for d in sorted(p.iterdir()) if d.is_dir() for sp in parts_in(d)]
        if inside:
            return inside, True
    return found, False


def _format_args(fmt: str, cutout_linear: bool) -> list[str]:
    args = ["--output_format", "video"] if fmt == "video" else ["--output_format", "exr", "--exr_dtype", fmt]
    return args + (["--cutout_linear"] if cutout_linear and fmt == "video" else [])


def ask_recolor(ui: UI, input_path, clips) -> list[list[str]] | None:
    """If an earlier run saved the N / G parts for what was dropped, offer new respill colours from them without the
    network. Returns recolor.py's arguments, one list per clip, or None to go on to a normal run."""
    found, output_folder = find_parts(input_path, clips)
    usable = []
    for p in found:
        why = p.problem()
        if why:
            print(f"  Saved parts for {p.clip} cannot be used: {why}.")
        else:
            usable.append(p)
    found = usable
    if not found:
        return None
    ui.subheader("Saved Parts")
    for p in found:
        if p.stale:
            print(f"  Note: the last run in {p.folder} did not save parts, so those for {p.clip} come from an earlier "
                  f"run: new colours from them can differ from that folder's current matte and fg.")
    names = ", ".join(p.clip for p in found)
    if output_folder:
        print(f"  This output folder holds the N / G parts an earlier run saved for: {names}.")
    else:
        of = f" (for {len(found)} of {len(clips)} clips)" if len(clips) > 1 else ""
        print(f"  An earlier run saved the N / G parts{of}: {names}.")
        pick = ui.choices("New colours from the saved parts, or run the network again?",
                          ["New respill colours from the saved parts (no network; the matte stays as it is)",
                           "Run the network again (all the usual questions)"], default=1)
        if pick == 2:
            return None

    print("  The matte and the despilled foreground (auto) stay as the earlier run wrote them. Enter one or more\n"
          "  colours, separated by spaces: black | grey | #rrggbb[@strength] | r,g,b | hsk:hue,sat,strength")
    colours = _ask_colours(ui, default=None, allow_auto=False)

    earlier = [p.earlier() for p in found]
    use_earlier = False
    if all(earlier):
        if all(e == earlier[0] for e in earlier):
            outs, fmt, lin = earlier[0]
            same = f"As the earlier run: {', '.join(outs)}, {_FORMAT_TEXT[fmt]}" + (", linear cutout" if lin else "")
        else:
            same = "As each clip's earlier run (its outputs and format)"
        use_earlier = ui.choices("Select the outputs for the new colours:", [same, "Choose them"], default=1) == 1
    if use_earlier:
        per_clip = earlier
    else:
        print("  Written for every colour (the matte is not written again): 1) fg  2) cutout  3) checker")

        def val(v):
            nums = [int(n) for n in v.replace(",", " ").split()]
            if not nums or not all(1 <= n <= len(COLOUR_OUTPUTS) for n in nums):
                return None
            return [o for i, o in enumerate(COLOUR_OUTPUTS, 1) if i in nums]
        outs = ui.ask("Outputs (numbers separated by spaces)", default="1 2 3", validator=val)
        outs = val(outs) if isinstance(outs, str) else outs
        fmt_args = ask_output_format(ui)                     # [] or [..., "--exr_dtype", "half" | "float"]
        fmt, lin = (fmt_args[-1] if fmt_args else "video"), False
        if fmt == "video" and "cutout" in outs:
            lin = ui.choices("Select Cutout Color Space & Alpha Mode:",
                             ["Straight sRGB color with linear alpha (Default / Standard compatibility)",
                              "Straight linear color with linear alpha (VFX linear)"], default=1) == 2
        per_clip = [(outs, fmt, lin)] * len(found)

    fps = None  # video needs the clip's frame rate: from the earlier run's settings file, else asked once
    if any(fmt == "video" and not p.fps for p, (_o, fmt, _l) in zip(found, per_clip)):
        fps = str(ui.ask("Frame rate of the video outputs (the earlier run's settings file is missing)",
                         default="24", validator=lambda v: v if float(v) > 0 else None))

    runs = []
    for p, (outs, fmt, lin) in zip(found, per_clip):
        args = ["--parts", p.prefix, "--respill", *colours, "--output_dir", p.folder, "--outputs", *outs,
                *_format_args(fmt, lin)]
        if p.fps or fps:
            args += ["--fps", p.fps or fps]
        runs.append(args)
    print(f"  The new files go next to the earlier run's, named by colour ({found[0].clip}_fg_<colour>, ...).")
    return runs


def ask_screen(ui: UI) -> str:
    pick = ui.choices("Select the screen colour for the automatic key:",
                      ["Auto - decide from frames across the clip (stops if unclear)", "Green screen", "Blue screen",
                       "Other - enter its colour as #rrggbb"], default=1)
    if pick == 4:
        return ui.ask("Screen colour (#rrggbb)", validator=lambda v: v if key_settings(v) else None)
    return ("auto", "green", "blue")[pick - 1]


def ask_quality(ui: UI, choice: LaunchChoice, what: str):
    """CK2 hint trust: None = the model's default for this hint (infer.py picks it), or a value."""
    if choice.gf:
        return None
    q = choice.entry.hint_quality
    pick = ui.choices(f"Select Hint Trust/Quality for {what}:",
                      [f"Model default (key {q.get('key')}, full hint video {q.get('video')}, first frame "
                       f"{q.get('first-frame')})",
                       "High Quality (0.95 - clean artist-provided matte)",
                       "Medium Quality (0.75 - rough automated hint)",
                       "Custom Value (0.0 to 1.0)"], default=1)
    if pick == 1:
        return None
    if pick in (2, 3):
        return (0.95, 0.75)[pick - 2]
    return float(ui.ask("Enter custom quality value [0.0 - 1.0]", default="0.75",
                        validator=lambda v: float(v) if 0.0 <= float(v) <= 1.0 else None))


def ask_output_format(ui: UI) -> list[str]:
    """[] for video previews (upstream's default), else the EXR flags."""
    pick = ui.choices("Select the output format:",
                      ["Video previews - MP4 / ProRes 4444 cutouts, display-referred, clipped to 0-1 (needs ffmpeg)",
                       "EXR sequences - scene-linear, keeps values above 1 (HDR), for compositing"], default=1)
    if pick == 1:
        return []
    dtype = ui.choices("Select the EXR pixel type:",
                       ["Half float (16-bit, the VFX standard)", "Full float (32-bit)"], default=1)
    return ["--output_format", "exr", "--exr_dtype", ("half", "float")[dtype - 1]]


def ask_matte_edits(ui: UI) -> list[str]:
    if not ui.confirm("Edit your matte before use (invert, grow / shrink, blur)?", default=False):
        return []
    args = []
    if ui.confirm("Invert it (white must be the subject)?", default=False):
        args.append("--hint_invert")
    grow = float(ui.ask("Grow (+) or shrink (-) by pixels", default="0", validator=float))
    blur = float(ui.ask("Blur (Gaussian sigma in pixels)", default="0",
                        validator=lambda v: float(v) if float(v) >= 0 else None))
    if grow:
        args += ["--hint_grow", f"{grow:g}"]
    if blur:
        args += ["--hint_blur", f"{blur:g}"]
    return args
