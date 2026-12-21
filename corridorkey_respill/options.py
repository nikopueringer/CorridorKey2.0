"""Which command-line combinations are allowed, and what each choice resolves to.

Everything is checked before a model loads, and an unsupported combination is an error, never a silent switch
(upstream's rule). resolve(args) returns a Plan; infer.py and run_interactive.py share it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import registry as R
from .hints import KeyHint, MatteEdit, key_settings
from .light import Respill, parse_respill_list

HINT_MODES = ("none", "key", "first-frame", "video")
COLOUR_OUTPUTS = {"fg", "cutout", "checker"}
ALLOWED_OUTPUTS = {"alpha", "fg", "checker", "cutout", "hint"}
# --size auto (the default with --arch or no model flags): the 1024 model when both sides of the input are at most
# AUTO_SIZE_LIMIT pixels, else the 2048 model
AUTO_SIZE_LIMIT = 1024
# --fit for the fork's CK2 models. Square, chosen 2026-12-17 after tests/fit_compare.py on real 16:9 clips: at 1080p
# native cut holes / keyed background props that square did not; at 4K the two were nearly equal.
CK2_DEFAULT_FIT = "square"


class OptionError(ValueError):
    pass


@dataclass
class Plan:
    entry: R.ModelEntry
    arch: str
    kind: str                       # respill | stock
    fit: str
    fit_size: int | None
    hint_mode: str                  # none | key | first-frame | video | video+first-frame
    hint_quality: float | None
    carry: bool
    carry_quality: float
    key: KeyHint | None
    edit: MatteEdit | None
    respill: list[Respill]
    outputs: set
    despill_strength: float
    save_parts: bool = False
    notes: list[str] = field(default_factory=list)
    # video+first-frame: frame 1's trust (your matte for frame 1 has its own default); None = hint_quality
    first_frame_quality: float | None = None

    def settings(self) -> dict:
        return {"Model": self.entry.label(), "Weights": str(self.entry.file), "Fit": self.fit + (
                    f" ({self.fit_size}x{self.fit_size})" if self.fit == "square" else ""),
                "Hint Mode": self.hint_mode, "Hint Edits": self.edit.describe() if self.edit else "none",
                "Screen": (self.key.screen if self.key else "-"),
                "Hint Quality (fork)": self.hint_quality,
                **({"First Frame Hint Quality (fork)": self.first_frame_quality}
                   if self.first_frame_quality is not None else {}),
                "Hint Carry": self.carry,
                "Respill": ", ".join(r.spec for r in self.respill) or "auto", "Save Parts": self.save_parts}


def parse_outputs(values) -> set:
    if not values:
        return {"alpha", "fg"}
    aliases = {"raw_fg": "fg", "foreground": "fg"}
    out = set()
    for value in values:
        for part in str(value).split(","):
            part = part.strip().lower()
            if part:
                out.add(aliases.get(part, part))
    bad = sorted(out - ALLOWED_OUTPUTS)
    if bad:
        raise OptionError(f"unsupported --outputs value(s): {bad}")
    return out


def auto_size(input_path: str) -> tuple[int, str]:
    """--size auto: 2048 if the input's longer side is over 1024 pixels, else 1024; and why."""
    from .fit import probe_input_hw
    h, w = probe_input_hw(input_path)
    size = 2048 if max(h, w) > AUTO_SIZE_LIMIT else 1024
    why = (f"longer side {max(h, w)} > {AUTO_SIZE_LIMIT}" if size == 2048
           else f"both sides <= {AUTO_SIZE_LIMIT}")
    return size, f"--size auto: input {w}x{h} ({why}) -> the {size} model"


def check_paths(args) -> None:
    """Missing input and hint files, reported before anything loads (not after the model and its prepasses)."""
    for flag, path in (("--input", args.input), ("--hint_first_frame", args.hint_first_frame),
                       ("--hint_video", args.hint_video)):
        if path and not os.path.exists(path):
            raise OptionError(f"{flag} {path}: no such file or folder")


def resolve(args) -> Plan:
    notes = []
    size = args.size
    if size is not None and (args.model or args.weights):
        raise OptionError("--size picks among the --arch models: do not combine it with --model or --weights")
    if args.model is None and args.weights is None and size in (None, "auto"):
        try:
            size, why = auto_size(args.input)
        except ValueError as e:
            raise OptionError(f"{e} (needed to choose the model size; or pass --size 1024 / 2048)") from None
        notes.append(why)
    entry = R.resolve(model=args.model, arch=args.arch, size=size, weights=args.weights)
    arch, kind = entry.arch, entry.kind
    gf = arch == "gf"

    # ---- fit
    if gf:
        if args.fit == "native":
            raise OptionError("GreenFormer only runs at its own square size: --fit native is not available "
                              "(drop --fit or pass --fit square)")
        fit = "square"
    elif kind == "stock":
        if args.fit == "square":
            raise OptionError("--fit square is for the fork's models; the stock weights run as upstream does "
                              "(--fit native)")
        fit = "native"
    else:
        fit = args.fit or CK2_DEFAULT_FIT
        if fit is None:
            raise OptionError("choose --fit square (the frame resized to the model's trained size, "
                              f"{entry.size}x{entry.size}) or --fit native (the frame at its own size, as upstream)")
    if args.model_scale != 1.0 and (gf or fit == "square"):
        raise OptionError("--model_scale only applies to --fit native (CK2)")

    # ---- hint mode
    first, video = args.hint_first_frame, args.hint_video
    mode = args.hint
    if mode is None:
        if first and video:
            mode = "video+first-frame"
        elif first:
            mode = "first-frame"
        elif video:
            mode = "video"
        else:
            mode = "key" if gf else "none"
    else:
        need = {"first-frame": ("--hint_first_frame", first), "video": ("--hint_video", video)}
        if mode in need and not need[mode][1]:
            raise OptionError(f"--hint {mode} needs {need[mode][0]} PATH (your matte)")
        if mode in ("none", "key") and (first or video):
            raise OptionError(f"--hint {mode} takes no matte: drop --hint_first_frame / --hint_video")
        if mode == "first-frame" and video:
            raise OptionError("--hint first-frame with --hint_video: pass --hint video (or drop --hint_video)")
        if mode == "video" and first:
            mode = "video+first-frame"
    if gf and mode == "none":
        raise OptionError("GreenFormer needs a hint on every frame: use --hint key (an automatic key of the plate) "
                          "or --hint video (your own matte for every frame)")
    if gf and "first-frame" in mode:
        raise OptionError("GreenFormer works frame by frame and cannot carry a first-frame matte through the clip: "
                          "use --hint key or --hint video")

    # ---- key
    key = None
    if mode == "key":
        screen = args.screen or "auto"
        if screen.strip().lower() != "auto":
            key_settings(screen)    # validates the value
        key = KeyHint(screen)
    elif args.screen is not None:
        raise OptionError("--screen only applies to --hint key")

    # ---- matte edits
    edit = MatteEdit(bool(args.hint_invert), float(args.hint_grow or 0.0), float(args.hint_blur or 0.0))
    if edit.active() and mode in ("none", "key"):
        raise OptionError("--hint_invert / --hint_grow / --hint_blur edit your own matte: they need --hint "
                          "first-frame or --hint video")
    if edit.blur < 0:
        raise OptionError("--hint_blur must be >= 0")
    edit = edit if edit.active() else None

    # ---- hint quality and carry
    first_quality = None
    if gf:
        for flag, name in (("hint_quality", "--hint_quality"), ("carry_hint_quality", "--carry_hint_quality")):
            if getattr(args, flag) is not None:
                raise OptionError(f"{name}: GreenFormer has no hint-quality input")
        if args.no_carry_hint or args.carry_hint:
            raise OptionError("--carry_hint / --no_carry_hint: GreenFormer has no temporal windows to carry hints "
                              "between")
        quality, carry = None, False
    else:
        if mode == "none":
            if args.hint_quality is not None:
                raise OptionError("--hint_quality needs a hint (--hint key, first-frame or video)")
            quality = 0.0
        else:
            quality = args.hint_quality
            if quality is None:
                quality = float(entry.hint_quality.get(mode.split("+")[0], 0.95))
            if not 0.0 <= quality <= 1.0:
                raise OptionError("--hint_quality must be between 0 and 1")
            if mode == "video+first-frame":
                # Frame 1 gets your first-frame matte: it keeps that hint's own default trust (a hand-made matte
                # is usually cleaner than a hint video); an explicit --hint_quality sets both.
                first_quality = (quality if args.hint_quality is not None
                                 else float(entry.hint_quality.get("first-frame", 0.95)))
        if args.no_carry_hint and args.carry_hint:
            raise OptionError("--carry_hint and --no_carry_hint contradict each other")
        carry = (mode != "key") if not (args.carry_hint or args.no_carry_hint) else bool(args.carry_hint)
        if mode == "key" and not args.carry_hint:
            notes.append("hint carry is off for --hint key (the key is on every frame; --carry_hint turns it on)")
        if not carry and args.carry_hint_quality is not None:
            raise OptionError("--carry_hint_quality has no effect with the hint carry off")

    # ---- CK2-only memory / window settings
    if gf:
        for flag in ("hann_chunk", "hann_stride"):
            if getattr(args, flag) is not None:
                raise OptionError(f"--{flag}: GreenFormer runs frame by frame (no temporal windows)")
        if args.low_vram:
            raise OptionError("--low_vram: GreenFormer runs frame by frame and needs no low-VRAM mode")
        if args.stage2_batch != 1:
            raise OptionError("--stage2_batch: GreenFormer has no stage 2")

    # ---- respill colours
    try:
        respill = parse_respill_list(args.respill)
    except ValueError as e:
        raise OptionError(str(e)) from None
    if kind == "stock":
        if any(not r.auto for r in respill):
            raise OptionError("--respill colours need one of the fork's models; the stock weights have no N / G "
                              "heads (use --model ck2-2048, for example)")
        if args.save_parts:
            raise OptionError("--save_parts needs one of the fork's models (the stock weights have no N / G heads)")
    for r in respill:
        notes.append(f"respill: {r.describe()}")
        notes += [f"[WARNING] {w}" for w in r.warnings()]

    # ---- outputs
    outputs = parse_outputs(args.outputs)
    if "hint" in outputs and mode == "none":
        raise OptionError("--outputs hint: there is no hint (--hint none)")
    if any(not r.auto for r in respill) and not (outputs & COLOUR_OUTPUTS) and not args.save_parts:
        raise OptionError("--respill colours are written as fg / cutout / checker: add one of them to --outputs")

    # ---- upstream's extra despill
    if kind == "respill":
        if args.despill_strength not in (None, 0.0):
            raise OptionError("--despill_strength: the fork's models already output a despilled foreground; "
                              "upstream's extra despill would despill it twice (leave it at 0)")
        despill = 0.0
    else:
        despill = 0.5 if args.despill_strength is None else float(args.despill_strength)

    return Plan(entry=entry, arch=arch, kind=kind, fit=fit, fit_size=entry.size if fit == "square" else None,
                hint_mode=mode, hint_quality=quality, carry=carry,
                carry_quality=0.95 if args.carry_hint_quality is None else float(args.carry_hint_quality),
                key=key, edit=edit, respill=respill if kind == "respill" else [], outputs=outputs,
                despill_strength=despill, save_parts=bool(args.save_parts), notes=notes,
                first_frame_quality=first_quality)


# Peak extra GPU memory of the CK2 full-resolution refiner per megapixel of model input (eager, bf16 autocast,
# one frame at a time); auto VRAM subtracts it from the budget. Measured 2026-12-17 (tests/e2e, torch 2.9.1): reserved
# memory +4.9 GB at 2048 x 2048 (1.16 GB/MP), +2.1 GB at 1920 x 1088 (1.0 GB/MP).
REFINER_GB_PER_MP = 1.2


def stage2_extra_gb_per_mp(plan: Plan) -> float:
    if plan.arch != "ck2" or plan.kind != "respill":
        return 0.0
    from .weights import describe
    return REFINER_GB_PER_MP if describe(plan.entry.file).get("refiner") else 0.0
