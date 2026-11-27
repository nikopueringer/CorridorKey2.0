"""Render settings for the selected clip(s), or the defaults for new clips.

Every clip owns its settings (Clip.settings). The panel shows the first selected
clip's values and applies an edit to all selected clips that are not running; with
nothing selected it edits the defaults, which are remembered between sessions.
Scratch and output folders are app-level and always edit the defaults.
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Callable

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .clips import RUNNING, Clip
from .command import (
    ALL_OUTPUTS, DEFAULT_TEMP_DIR, GLOBAL_FIELDS, MAX_KEEP_TAKES, MODEL_SCALE_PRESETS, JobSettings,
    resolve_settings,
)
from .widgets import PathEdit, Section, SliderSpin, combo, select
from corridorkey.display_mapping import PRESET_OPTIONS

OUTPUT_LABELS = {"alpha": "Alpha matte", "fg": "Foreground",
                 "cutout": "Cutout (RGBA)", "checker": "Checker preview"}
OUTPUT_TIPS = {
    "alpha": "The predicted matte.",
    "fg": "Processed foreground RGB with the selected despill; same RGB as Cutout, without alpha.",
    "cutout": "The same foreground RGB plus straight alpha: ProRes 4444 .mov or RGBA EXR.",
    "checker": "Foreground over a checkerboard with despill, for review.",
}
WINDOWS = [("80 / 40 · max continuity", "80/40"), ("48 / 24", "48/24"), ("24 / 12", "24/12"),
           ("8 / 4", "8/4"), ("1 / 1 · single frames", "1/1"), ("Custom", "custom")]
SETTINGS_KEY = "job"


class SettingsPanel(QScrollArea):
    changed = Signal()
    copy_to_all_requested = Signal()
    reset_requested = Signal()
    make_default_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._loading = False
        self._defaults = JobSettings()
        self._targets: list[Clip] = []
        self._shown = JobSettings()
        # edit_handler(clips, control, text, mutate): lets the window record an undo
        # step around mutate(). Without one, edits apply immediately.
        self.edit_handler: Callable | None = None
        self._sequence_source: bool | None = None
        self._camera_profile_selected = False
        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 0, 6, 0)
        column.setSpacing(0)
        column.addWidget(self._target_bar())
        self._sections = QWidget()
        inner = QVBoxLayout(self._sections)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(0)
        column.addWidget(self._sections)
        for section in (self._outputs_group(), self._preview_group(), self._hints_group(), self._memory_group(),
                        self._frames_group(), self._color_group(), self._range_group(),
                        self._folder_group()):
            inner.addWidget(section)
        column.addStretch(1)
        self.setWidget(body)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        try:
            saved = json.loads(QSettings().value(SETTINGS_KEY, "{}"))
        except (TypeError, ValueError):
            saved = {}
        self.load(JobSettings.from_dict(saved if isinstance(saved, dict) else {}))

    def _target_bar(self) -> QWidget:
        bar = QWidget()
        column = QVBoxLayout(bar)
        column.setContentsMargins(0, 4, 0, 10)
        column.setSpacing(6)
        self.target_label = QLabel("Defaults for new clips")
        self.target_label.setObjectName("subtle")
        self.target_label.setWordWrap(True)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.copy_all_button = QPushButton("Copy to all clips")
        self.copy_all_button.setToolTip("Give every clip that is not running these settings.")
        self.make_default_button = QPushButton("Set as defaults")
        self.make_default_button.setToolTip("Use these settings for clips added from now on.")
        self.reset_button = QPushButton("Reset")
        self.reset_button.setToolTip("Selected clips: go back to the defaults for new clips.\n"
                                     "Nothing selected: restore the factory defaults.")
        self.copy_all_button.clicked.connect(self.copy_to_all_requested)
        self.make_default_button.clicked.connect(self.make_default_requested)
        self.reset_button.clicked.connect(self.reset_requested)
        for button in (self.copy_all_button, self.make_default_button, self.reset_button):
            row.addWidget(button)
        column.addWidget(self.target_label)
        column.addLayout(row)
        return bar

    def _outputs_group(self) -> Section:
        box = Section("Outputs")
        form = box.form
        grid = QGridLayout()
        grid.setVerticalSpacing(8)
        self.outputs: dict[str, QCheckBox] = {}
        for i, key in enumerate(ALL_OUTPUTS):
            check = QCheckBox(OUTPUT_LABELS[key])
            check.setToolTip(OUTPUT_TIPS[key])
            check.toggled.connect(self._on_output_toggled)
            self.outputs[key] = check
            grid.addWidget(check, i // 2, i % 2)
        form.addRow(grid)
        self.format = combo([("ProRes 4444 · MOV", "prores"),
                             ("EXR sequence · HDR", "exr"),
                             ("H.264 · ProRes 4444 cutout", "video")])
        self.preview_format = combo([("H.264 · MP4", "video"),
                                     ("Same as result", "match")])
        self.preview_format.setToolTip("Format of the checkerboard preview only. "
                                       "MP4 can be saved alongside an EXR or ProRes result.")
        self.exr_dtype = combo([("Half float", "half"), ("Full float", "float")])
        self.cutout_colour = combo([("sRGB", "srgb"), ("Linear", "linear")])
        self.cutout_colour.setToolTip("Encoding shared by working-RGB Foreground and Cutout videos. Alpha stays straight and linear. "
                                      "Camera/source RGB uses its own colour encoding.")
        self.cutout_alpha = combo([("Straight", "straight"), ("Premultiplied", "premultiplied")])
        self.cutout_alpha.setToolTip("Straight: cutout RGB is the full foreground colour and alpha is separate.\n"
                                     "Premultiplied: cutout RGB is multiplied by alpha, as some compositors expect.")
        self.despill = SliderSpin()
        self.despill.setToolTip("0 = no despill, 1 = full. Applies equally to Foreground, Cutout and Checker in processed modes.")
        form.addRow("Result format", self.format)
        form.addRow("Checker preview", self.preview_format)
        form.addRow("EXR type", self.exr_dtype)
        form.addRow("Video RGB encoding", self.cutout_colour)
        form.addRow("Cutout alpha", self.cutout_alpha)
        form.addRow("Despill", self.despill)
        self.despill_color = combo([("Auto", "auto"), ("Green", "green"), ("Blue", "blue")])
        self.despill_color.setToolTip("Which spill colour to remove. Auto picks green or blue from the clip.")
        self.despill_method = combo([("Average", "average"), ("Max · gentle", "max"),
                                     ("Min · strong", "min")])
        self.despill_method.setToolTip("How the spill limit is computed from the other two channels.\n"
                                       "Average is the default; Max removes less, Min removes more.")
        form.addRow("Despill colour", self.despill_color)
        form.addRow("Despill method", self.despill_method)
        for widget in (self.format, self.preview_format, self.exr_dtype, self.cutout_colour,
                       self.cutout_alpha, self.despill_color, self.despill_method):
            widget.currentIndexChanged.connect(self._on_change)
        self.despill.valueChanged.connect(self._on_change)
        return box

    def _hints_group(self) -> Section:
        box = Section("Hint trust")
        form = box.form
        self.hint_quality = SliderSpin()
        self.hint_quality.setToolTip("How far the model trusts a hint you provide:\n"
                                     "0.95 clean artist matte · 0.75 rough automated hint ·\n"
                                     "0.5 or less loose scribble.")
        self.carry = QCheckBox("Carry the model's own matte between windows")
        self.carry.setToolTip("Feeds each window's prediction forward as a hint (Hann carry).")
        self.carry_quality = SliderSpin()
        self.carry_quality.setToolTip("How far the model trusts its carried predictions.")
        form.addRow("Provided hint", self.hint_quality)
        form.addRow(self.carry)
        form.addRow("Carried hint", self.carry_quality)
        self.hint_quality.valueChanged.connect(self._on_change)
        self.carry.toggled.connect(self._on_change)
        self.carry_quality.valueChanged.connect(self._on_change)
        return box

    def _memory_group(self) -> Section:
        box = Section("GPU memory")
        form = box.form
        self.vram_mode = combo([("Auto · fit to free memory", "auto"), ("Manual", "manual")])
        self.vram_mode.setToolTip("Auto picks the largest window that fits each clip.")
        self.low_vram = QCheckBox("Low-VRAM mode (staged, slower)")
        self.window = combo(WINDOWS)
        self.window.setToolTip("Frames per stage-1 window / frames between windows.\n"
                               "Bigger windows: steadier over time, more VRAM.")
        self.chunk, self.stride = QSpinBox(), QSpinBox()
        for spin in (self.chunk, self.stride):
            spin.setRange(1, 400)
            spin.valueChanged.connect(self._on_window_spin)
        pair = QHBoxLayout()
        pair.addWidget(self.chunk)
        pair.addWidget(QLabel("/"))
        pair.addWidget(self.stride)
        self.temp_dir = PathEdit("Scratch folder", placeholder=DEFAULT_TEMP_DIR)
        self.temp_dir.setToolTip("Where feature caches go while a clip runs.")
        self.model_scale = combo([(label, value) for value, label in MODEL_SCALE_PRESETS])
        self.model_scale.setToolTip("Lower values run the model at a reduced size and upscale the "
                                    "matte and foreground: much faster, with less fine detail.")
        form.addRow("Internal resolution", self.model_scale)
        form.addRow("Mode", self.vram_mode)
        form.addRow(self.low_vram)
        form.addRow("Window", self.window)
        form.addRow("Chunk / stride", pair)
        form.addRow("Scratch", self.temp_dir)
        self.model_scale.currentIndexChanged.connect(self._on_change)
        self.vram_mode.currentIndexChanged.connect(self._on_change)
        self.low_vram.toggled.connect(self._on_change)
        self.window.currentIndexChanged.connect(self._on_window_preset)
        self.temp_dir.changed.connect(self._on_change)
        return box

    def _frames_group(self) -> Section:
        box = Section("Frame sequences", expanded=False)
        form = box.form
        self.frame_colour = combo([("Auto · EXR linear, PNG/JPG sRGB", "auto"),
                                   ("Scene-linear", "linear"), ("sRGB", "srgb")])
        self.fps = QDoubleSpinBox()
        self.fps.setRange(1.0, 240.0)
        self.fps.setDecimals(3)
        self.fps.setToolTip("Playback and output frame rate for image-sequence folders. "
                            "Video clips use the frame rate recorded in the video.")
        form.addRow("Colour", self.frame_colour)
        form.addRow("Sequence FPS", self.fps)
        self.frame_colour.currentIndexChanged.connect(self._on_change)
        self.fps.valueChanged.connect(self._on_change)
        return box

    def _color_group(self) -> Section:
        box = Section("Camera colour", expanded=False)
        form = box.form
        self.color_output = combo([
            ("Processed · working RGB", "processed_working"),
            ("Processed · camera profile", "processed_source"),
            ("Original RGB + new alpha", "source_rgb"),
        ])
        self.color_output.setToolTip("Working output uses Rec.709 primaries (linear EXR, sRGB video). "
                                     "Camera-profile output uses the selected camera log/gamut in EXR and video. "
                                     "Original RGB bypasses despill. Float EXR preserves source values; "
                                     "video clips/quantizes them and uses lossy compression.")
        self.input_range = combo([("Auto from metadata", "auto"),
                                  ("Full range", "full"), ("Legal / video range", "legal")])
        self.input_range.setToolTip("Override the video code-value range when metadata is wrong.")
        self.color_warning = QLabel("Input profile is selected per clip. "
                                    "Original RGB + new alpha bypasses despill.")
        self.color_warning.setObjectName("subtle")
        self.color_warning.setWordWrap(True)
        form.addRow("Foreground output", self.color_output)
        form.addRow("Input code range", self.input_range)
        form.addRow(self.color_warning)
        self.color_output.currentIndexChanged.connect(self._on_change)
        self.input_range.currentIndexChanged.connect(self._on_change)
        return box

    def _preview_group(self) -> Section:
        box = Section("Display mapping")
        self.display_mapping = combo(PRESET_OPTIONS)
        self.display_mapping.setToolTip(
            "Original OpenDRT 1.1.0 Look presets, 100-nit SDR display. "
            "Base has minimal preferential adjustments. Other looks retain the upstream "
            "tone, hue and white-point choices. Choose the export scope below.")
        self.mapping_output = combo([
            ("SDR video + checker", "sdr"),
            ("Preview only", "off"),
        ])
        note = QLabel("Display mapping affects previews and optional video outputs only. "
                      "EXR remains scene-linear HDR, or uses the selected camera/source encoding.")
        note.setObjectName("subtle")
        note.setWordWrap(True)
        box.form.addRow("Preset", self.display_mapping)
        box.form.addRow("Apply to output", self.mapping_output)
        box.form.addRow(note)
        self.display_mapping.currentIndexChanged.connect(self._on_change)
        self.mapping_output.currentIndexChanged.connect(self._on_change)
        return box

    def _range_group(self) -> Section:
        box = Section("Frame range", expanded=False)
        form = box.form
        self.num_frames = QSpinBox()
        self.num_frames.setRange(0, 1_000_000)
        self.num_frames.setSpecialValueText("All frames")
        self.num_frames.setSuffix(" frames")
        self.num_frames.setToolTip("Process only part of each clip, for quick tests.")
        self.start_mode = combo([("From the start", "begin"), ("Centred segment", "middle"),
                                 ("Random segment", "random_middle")])
        self.start_mode.setToolTip("Which part of a video to take. Frame folders start at frame 1.")
        form.addRow("Length", self.num_frames)
        form.addRow("Take", self.start_mode)
        self.num_frames.valueChanged.connect(self._on_change)
        self.start_mode.currentIndexChanged.connect(self._on_change)
        return box

    def _folder_group(self) -> Section:
        box = Section("Output folder")
        form = box.form
        self.out_mode = combo([("Next to each clip · out_<name>", "beside"),
                               ("All in one folder", "custom")])
        self.out_parent = PathEdit("Output folder", placeholder="Folder for every out_<name>")
        form.addRow(self.out_mode)
        form.addRow(self.out_parent)
        self.keep_takes = QSpinBox()
        self.keep_takes.setRange(0, MAX_KEEP_TAKES)
        self.keep_takes.setSpecialValueText("Off")
        self.keep_takes.setToolTip("Keep this many previous renders of each clip as takes you can "
                                   "view and restore from the viewer. Takes use extra disk space. "
                                   "Applies to every clip.")
        form.addRow("Keep previous takes", self.keep_takes)
        self.out_mode.currentIndexChanged.connect(self._on_change)
        self.out_parent.changed.connect(self._on_change)
        self.keep_takes.valueChanged.connect(self._on_change)
        return box

    def settings(self) -> JobSettings:
        custom_folder = self.out_mode.currentData() == "custom"
        return JobSettings(
            outputs=[key for key in ALL_OUTPUTS if self.outputs[key].isChecked()],
            output_format=self.format.currentData(),
            preview_format=self.preview_format.currentData(),
            exr_dtype=self.exr_dtype.currentData(),
            cutout_linear=self.cutout_colour.currentData() == "linear",
            color_output=self.color_output.currentData(),
            input_range=self.input_range.currentData(),
            display_mapping=self.display_mapping.currentData(),
            mapping_output=self.mapping_output.currentData(),
            despill_strength=round(self.despill.value(), 3),
            despill_color=self.despill_color.currentData(),
            despill_method=self.despill_method.currentData(),
            cutout_premultiplied=self.cutout_alpha.currentData() == "premultiplied",
            model_scale=float(self.model_scale.currentData()),
            hint_quality=round(self.hint_quality.value(), 3),
            carry_hint=self.carry.isChecked(),
            carry_hint_quality=round(self.carry_quality.value(), 3),
            frame_colour=self.frame_colour.currentData(),
            frame_dir_fps=self.fps.value(),
            auto_vram=self.vram_mode.currentData() == "auto",
            low_vram=self.low_vram.isChecked(),
            hann_chunk=self.chunk.value(),
            hann_stride=self.stride.value(),
            temp_dir=self.temp_dir.text() or DEFAULT_TEMP_DIR,
            num_frames=self.num_frames.value(),
            start_mode=self.start_mode.currentData(),
            output_parent=self.out_parent.text() if custom_folder else "",
            keep_takes=self.keep_takes.value(),
        )

    # --- targets and defaults -------------------------------------------------

    def defaults(self) -> JobSettings:
        """The settings new clips start with (a copy)."""
        return self._defaults.copy()

    def set_defaults(self, defaults: JobSettings, persist: bool = True) -> None:
        self._defaults = defaults.copy()
        if persist:
            self._persist()

    def targets(self) -> list[Clip]:
        return list(self._targets)

    def editable_targets(self) -> list[Clip]:
        return [clip for clip in self._targets if clip.status != RUNNING]

    def set_targets(self, clips: list[Clip], force: bool = False) -> None:
        """Point the panel at the selected clips (none = the defaults). The widgets
        are reloaded only when the selection changes or ``force`` is set, so an edit
        in progress is not disturbed by the refresh it triggers."""
        clips = list(clips)
        changed = clips != self._targets or force
        self._targets = clips
        if changed:
            first = clips[0] if clips else None
            self._load_widgets(resolve_settings(first.settings if first else None, self._defaults))
        editable = self.editable_targets()
        frozen = bool(clips) and not editable
        self._sections.setEnabled(not frozen)
        # Copy to all and Set as defaults only read the shown settings, so they
        # stay usable while the selected clip renders; Reset would change nothing.
        self.copy_all_button.setEnabled(True)
        self.reset_button.setEnabled(not frozen)
        self.make_default_button.setEnabled(True)
        if not clips:
            text = "Defaults for new clips"
        elif frozen:
            text = ("Rendering \u2014 settings are locked for this clip" if len(clips) == 1
                    else f"Rendering \u2014 settings are locked for these {len(clips)} clips")
        elif len(clips) == 1:
            text = f"Editing {clips[0].name}"
        else:
            text = f"Editing {len(clips)} clips"
            if len(editable) != len(clips):
                text += f" ({len(clips) - len(editable)} running, locked)"
        self.target_label.setText(text)
        self.target_label.setToolTip(text)

    def load(self, s: JobSettings) -> None:
        """Make ``s`` the defaults and show them (nothing selected)."""
        self._defaults = s.copy()
        self._targets = []
        self._load_widgets(s)
        self.set_targets([])

    def _load_widgets(self, s: JobSettings) -> None:
        self._loading = True
        for key, check in self.outputs.items():
            check.setChecked(key in s.outputs)
        if not any(check.isChecked() for check in self.outputs.values()):
            self.outputs["alpha"].setChecked(True)
        select(self.format, s.output_format)
        select(self.preview_format, s.preview_format)
        select(self.exr_dtype, s.exr_dtype)
        select(self.cutout_colour, "linear" if s.cutout_linear else "srgb")
        select(self.cutout_alpha, "premultiplied" if s.cutout_premultiplied else "straight")
        select(self.despill_color, s.despill_color)
        select(self.despill_method, s.despill_method)
        self._select_model_scale(s.model_scale)
        select(self.color_output, s.color_output)
        select(self.input_range, s.input_range)
        select(self.display_mapping, s.display_mapping)
        select(self.mapping_output, s.mapping_output)
        self.despill.setValue(s.despill_strength)
        self.hint_quality.setValue(s.hint_quality)
        self.carry.setChecked(s.carry_hint)
        self.carry_quality.setValue(s.carry_hint_quality)
        select(self.frame_colour, s.frame_colour)
        self.fps.setValue(s.frame_dir_fps)
        select(self.vram_mode, "auto" if s.auto_vram else "manual")
        self.low_vram.setChecked(s.low_vram)
        self.chunk.setValue(s.hann_chunk)
        self.stride.setMaximum(self.chunk.value())
        self.stride.setValue(s.hann_stride)
        select(self.window, f"{self.chunk.value()}/{self.stride.value()}")
        if self.window.currentData() != f"{self.chunk.value()}/{self.stride.value()}":
            select(self.window, "custom")
        self.temp_dir.setText("" if s.temp_dir == DEFAULT_TEMP_DIR else s.temp_dir)
        self.num_frames.setValue(s.num_frames)
        select(self.start_mode, s.start_mode)
        select(self.out_mode, "custom" if s.output_parent else "beside")
        self.out_parent.setText(s.output_parent)
        self.keep_takes.setValue(max(0, min(int(s.keep_takes), MAX_KEEP_TAKES)))
        self._loading = False
        self._sync_enabled()
        self._shown = self.settings()

    def _select_model_scale(self, value: float) -> None:
        box = self.model_scale
        presets = len(MODEL_SCALE_PRESETS)
        while box.count() > presets:  # drop a previous custom entry
            box.removeItem(box.count() - 1)
        for index in range(presets):
            if abs(float(box.itemData(index)) - value) < 1e-3:
                box.setCurrentIndex(index)
                return
        box.addItem(f"Custom · {value:g}", value)
        box.setCurrentIndex(box.count() - 1)

    def set_sequence_source(self, is_sequence: bool | None) -> None:
        """Enable sequence timing only while an image folder is selected."""
        self._sequence_source = is_sequence
        self._sync_enabled()

    def set_camera_profile_selected(self, selected: bool, video: bool = True) -> None:
        self._camera_profile_selected = selected
        self._camera_profile_video_selected = video
        # Selection only controls editability. Keep the shared range setting
        # for other camera clips, including when a saved queue has no selection.
        self._sync_enabled()

    def _persist(self) -> None:
        QSettings().setValue(SETTINGS_KEY, json.dumps(self._defaults.to_dict()))

    def _on_change(self) -> None:
        if self._loading:
            return
        self._sync_enabled()
        new = self.settings().to_dict()
        old = self._shown.to_dict()
        changes = {key: value for key, value in new.items() if value != old[key]}
        if not changes:
            return
        self._shown = JobSettings.from_dict(new)
        control = "settings:" + ",".join(sorted(changes))
        if self.edit_handler is not None:
            self.edit_handler(self.editable_targets(), control, "Change settings",
                              lambda: self.apply_changes(changes))
        else:
            self.apply_changes(changes)
        self.changed.emit()

    def apply_changes(self, changes: dict) -> None:
        """Apply the edited fields to the editable targets (or the defaults), leaving
        every other field of every clip alone. App-level fields always go to the defaults."""
        defaults_changed = False
        shared = {key: value for key, value in changes.items() if key in GLOBAL_FIELDS}
        own = {key: value for key, value in changes.items() if key not in GLOBAL_FIELDS}
        if shared:
            self._defaults = replace(self._defaults, outputs=list(self._defaults.outputs), **shared)
            defaults_changed = True
        if self._targets:
            for clip in self.editable_targets():
                base = resolve_settings(clip.settings, self._defaults)
                clip.settings = replace(base, outputs=list(base.outputs), **{
                    key: (list(value) if isinstance(value, list) else value) for key, value in own.items()})
        elif own:
            self._defaults = replace(self._defaults, outputs=list(self._defaults.outputs), **{
                key: (list(value) if isinstance(value, list) else value) for key, value in own.items()})
            defaults_changed = True
        if defaults_changed:
            self._persist()

    def _on_output_toggled(self, checked: bool) -> None:
        # At least one output stays on; infer.py has nothing to write otherwise.
        if not checked and not any(check.isChecked() for check in self.outputs.values()):
            check = self.sender()
            check.blockSignals(True)
            check.setChecked(True)
            check.blockSignals(False)
            return
        self._on_change()

    def _on_window_preset(self) -> None:
        preset = self.window.currentData()
        if preset != "custom" and not self._loading:
            chunk, stride = (int(v) for v in preset.split("/"))
            for spin, value in ((self.chunk, chunk), (self.stride, stride)):
                spin.blockSignals(True)
                if spin is self.stride:
                    spin.setMaximum(chunk)
                spin.setValue(value)
                spin.blockSignals(False)
        self._on_change()

    def _on_window_spin(self) -> None:
        if self._loading:
            return
        self.stride.blockSignals(True)
        self.stride.setMaximum(self.chunk.value())
        self.stride.blockSignals(False)
        self.window.blockSignals(True)
        select(self.window, f"{self.chunk.value()}/{self.stride.value()}")
        if self.window.currentData() != f"{self.chunk.value()}/{self.stride.value()}":
            select(self.window, "custom")
        self.window.blockSignals(False)
        self._on_change()

    def _sync_enabled(self) -> None:
        outputs = {key for key, check in self.outputs.items() if check.isChecked()}
        exr = self.format.currentData() == "exr"
        policy = self.color_output.currentData()
        if policy == "processed_source":
            format_tip = ("Foreground and cutout use the selected camera log/gamut in both video and EXR outputs. "
                          "EXR stores the camera-encoded values as float.")
        elif policy == "source_rgb":
            format_tip = ("Source RGB bypasses despill and display mapping. Float EXR preserves decoded source RGB values. "
                          "Video retains the source colour encoding but clips values to 0–1, "
                          "quantizes them and applies lossy compression.")
        else:
            format_tip = ("Working RGB uses Rec.709 primaries: video is sRGB encoded. "
                          "EXR is always scene-linear HDR. "
                          + "Video is limited to its representable range.")
        self.format.setToolTip(format_tip)
        self.preview_format.setEnabled("checker" in outputs)
        self.exr_dtype.setEnabled(exr and self.color_output.currentData() != "source_rgb")
        self.exr_dtype.setToolTip("Original RGB output is written as float EXR for precision."
                                  if self.color_output.currentData() == "source_rgb" else "EXR precision.")
        self.cutout_colour.setEnabled(bool(outputs & {"fg", "cutout"}) and not exr and
                                      policy == "processed_working")
        despill_on = (bool(outputs & {"fg", "cutout", "checker"}) and
                      self.color_output.currentData() != "source_rgb")
        self.despill.setEnabled(despill_on)
        self.despill_color.setEnabled(despill_on)
        self.despill_method.setEnabled(despill_on)
        self.cutout_alpha.setEnabled("cutout" in outputs)
        self.color_output.setEnabled(True)
        self.input_range.setEnabled(self._camera_profile_selected and
                                    getattr(self, "_camera_profile_video_selected", True))
        self.color_warning.setVisible(self._camera_profile_selected or
                                      self.color_output.currentData() == "source_rgb")
        self.color_warning.setText(
            "Source RGB bypasses despill and display mapping. Video clips/quantizes decoded source values and is lossy; "
            "use float EXR to preserve decoded RGB values."
            if policy == "source_rgb" and not exr else
            "Input profile is selected per clip. Original RGB + new alpha bypasses despill.")
        self.carry_quality.setEnabled(self.carry.isChecked())
        manual = self.vram_mode.currentData() == "manual"
        self.low_vram.setEnabled(manual)
        self.window.setEnabled(manual)
        self.chunk.setEnabled(manual)
        self.stride.setEnabled(manual)
        self.start_mode.setEnabled(self.num_frames.value() > 0)
        self.out_parent.setEnabled(self.out_mode.currentData() == "custom")
        self.fps.setEnabled(self._sequence_source is not False)
