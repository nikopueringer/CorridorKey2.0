"""The selected clip's hint: found automatically from companion files, editable here."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSpinBox, QWidget

from .clips import HINT_FIRST_FRAME, HINT_NONE, HINT_VIDEO, RUNNING, Clip
from .theme import font
from .widgets import ElidedLabel, PathEdit, Section, combo, select

HINT_FILTER = ("Hints (*.png *.jpg *.jpeg *.exr *.mp4 *.mov *.avi *.mkv *.webm);;"
               "All files (*)")


class ClipBox(Section):
    edited = Signal(object)  # Clip

    def __init__(self, parent=None):
        super().__init__("Clip", parent=parent)
        # Set by the window: returns the viewer's current 0-based frame index, or None.
        self.current_frame_provider: Callable[[], int | None] | None = None
        # edit_handler(clips, control, text, mutate): lets the window record an undo
        # step around mutate(). Without one, edits apply immediately.
        self.edit_handler: Callable | None = None
        self._clip: Clip | None = None
        self._clips: list[Clip] = []
        self._loading = False
        self.name = QLabel()
        self.name.setObjectName("clipName")
        self.name.setFont(font(15, QFont.Weight.Bold, -0.3))
        self.where = ElidedLabel()
        self.where.setObjectName("subtle")
        self.kind = combo([("No hint", HINT_NONE),
                           ("Reference-frame matte", HINT_FIRST_FRAME),
                           ("Full hint video or folder", HINT_VIDEO)])
        self.kind.setToolTip(
            "No hint: the model picks the subject.\n"
            "Reference-frame matte: white = subject on one frame (the first by default, "
            "or the Hint frame below); the model tracks it forwards and backwards.\n"
            "Full hint video: a matte or roto for every frame.\n"
            "Companion files (<clip>_AlphaHint.*, <clip>FrameHint.png) are picked up on add.")
        self.path = PathEdit("Hint", pick_dir=False, file_filter=HINT_FILTER,
                             placeholder="None attached")
        from corridorkey.camera_color import PROFILES
        self.input_color = combo([(profile.label, profile_id)
                                  for profile_id, profile in PROFILES.items()])
        self.input_color.setToolTip("Select the camera log/gamut recorded by this clip. "
                                    "Choose Legacy for standard display video or linear frame sequences.")
        self.in_spin = QSpinBox()
        self.out_spin = QSpinBox()
        for spin, special, tip in ((self.in_spin, "Start", "First frame to render (1-based, as the viewer counts)."),
                                   (self.out_spin, "End", "Last frame to render, inclusive (1-based).")):
            spin.setRange(0, 10_000_000)
            spin.setSpecialValueText(special)
            spin.setToolTip(tip + "\nOverrides the global Frame range for this clip.")
        self.set_in_button = QPushButton("Set In")
        self.set_in_button.setToolTip("Use the viewer's current frame as the first frame.")
        self.set_out_button = QPushButton("Set Out")
        self.set_out_button.setToolTip("Use the viewer's current frame as the last frame.")
        self.hint_spin = QSpinBox()
        self.hint_spin.setRange(0, 10_000_000)
        self.hint_spin.setSpecialValueText("First")
        self.hint_spin.setToolTip("Frame the reference matte belongs to (1-based, as the viewer "
                                  "counts). First = the first frame of the rendered range.")
        self.set_hint_button = QPushButton("Set")
        self.set_hint_button.setToolTip("Use the viewer's current frame as the matte's frame.")
        hint_frame = QWidget()
        hint_row = QHBoxLayout(hint_frame)
        hint_row.setContentsMargins(0, 0, 0, 0)
        hint_row.addWidget(self.hint_spin)
        hint_row.addWidget(self.set_hint_button)
        frames = QWidget()
        row = QHBoxLayout(frames)
        row.setContentsMargins(0, 0, 0, 0)
        for widget in (self.in_spin, self.set_in_button, self.out_spin, self.set_out_button):
            row.addWidget(widget)
        self.form.addRow(self.name)
        self.form.addRow(self.where)
        self.form.addRow("Camera input", self.input_color)
        self.form.addRow("Alpha hint", self.kind)
        self.form.addRow(self.path)
        self.form.addRow("Hint frame", hint_frame)
        self.form.addRow("Frames", frames)
        self.estimate = QLabel()
        self.estimate.setObjectName("subtle")
        self.estimate.setWordWrap(True)
        self.estimate.setToolTip("Rough pre-render estimate from the clip size, frame range, "
                                 "internal resolution and output format. Auto memory may pick "
                                 "a smaller window; disk use depends on content.")
        self.form.addRow("Estimate", self.estimate)
        self.kind.currentIndexChanged.connect(self._on_edit)
        self.path.changed.connect(self._on_edit)
        self.input_color.currentIndexChanged.connect(self._on_color_edit)
        self.in_spin.valueChanged.connect(lambda _v: self._on_frames_edit("in"))
        self.out_spin.valueChanged.connect(lambda _v: self._on_frames_edit("out"))
        self.set_in_button.clicked.connect(lambda: self._set_from_viewer(self.in_spin))
        self.set_out_button.clicked.connect(lambda: self._set_from_viewer(self.out_spin))
        self.hint_spin.valueChanged.connect(lambda _v: self._on_hint_frame_edit())
        self.set_hint_button.clicked.connect(lambda: self._set_from_viewer(self.hint_spin))
        self.set_clips([])

    def set_clips(self, clips: list[Clip]) -> None:
        self._clips = [clip for clip in clips if clip.status != RUNNING]
        self._clip = self._clips[0] if len(self._clips) == 1 else None
        for widget in (self.kind, self.path, self.input_color, self.in_spin, self.out_spin,
                       self.hint_spin):
            widget.blockSignals(True)
        self._loading = True
        if self._clip is None:
            self.name.setText(f"{len(clips)} clips selected" if clips else "No clip selected")
            self.where.setText("Select a single clip to set its hint." if clips
                               else "Drop videos or frame folders anywhere in the window.")
            select(self.kind, HINT_NONE)
            self.path.setText("")
            self.in_spin.setValue(0)
            self.out_spin.setValue(0)
            self.hint_spin.setValue(0)
            selected_profiles = {clip.input_color_space for clip in self._clips}
            if len(selected_profiles) == 1:
                select(self.input_color, next(iter(selected_profiles)))
            else:
                self.input_color.setCurrentIndex(-1)
        else:
            clip = self._clip
            self.name.setText(clip.name)
            self.where.setText(("Frame sequence · " if clip.is_frames else "Video · ")
                               + str(clip.source))
            select(self.kind, clip.hint_kind)
            self.path.setText(str(clip.hint_path) if clip.hint_path else "")
            select(self.input_color, clip.input_color_space)
            self.in_spin.setValue(0 if clip.in_frame is None else clip.in_frame + 1)
            self.out_spin.setValue(0 if clip.out_frame is None else clip.out_frame + 1)
            self.hint_spin.setValue(0 if clip.hint_frame is None else clip.hint_frame + 1)
        self._loading = False
        for widget in (self.kind, self.path, self.input_color, self.in_spin, self.out_spin,
                       self.hint_spin):
            widget.blockSignals(False)
        self.refresh()

    def set_estimate(self, text: str) -> None:
        self.estimate.setText(text)
        self.estimate.setVisible(bool(text))

    def refresh(self) -> None:
        editable = self._clip is not None and self._clip.status != RUNNING
        self.kind.setEnabled(editable)
        self.path.setEnabled(editable and self.kind.currentData() != HINT_NONE)
        self.input_color.setEnabled(bool(self._clips))
        for widget in (self.in_spin, self.out_spin, self.set_in_button, self.set_out_button):
            widget.setEnabled(editable)
        hint_editable = (editable and self.kind.currentData() == HINT_FIRST_FRAME
                         and bool(self.path.text().strip()))
        self.hint_spin.setEnabled(hint_editable)
        self.set_hint_button.setEnabled(hint_editable)

    def _apply(self, clips: list[Clip], control: str, text: str, mutate: Callable[[], None]) -> None:
        if self.edit_handler is not None:
            self.edit_handler(clips, control, text, mutate)
        else:
            mutate()
        self.refresh()
        if clips:
            self.edited.emit(clips[0])

    def _on_edit(self) -> None:
        clip = self._clip
        if clip is None:
            return
        kind = self.kind.currentData()
        text = self.path.text()

        def mutate() -> None:
            clip.hint_kind = kind
            clip.hint_path = Path(text) if text and kind != HINT_NONE else None

        self._apply([clip], "hint", "Change alpha hint", mutate)

    def _on_color_edit(self) -> None:
        if self._loading:
            return
        profile_id = self.input_color.currentData()
        if profile_id is None or not self._clips:
            return
        clips = list(self._clips)

        def mutate() -> None:
            for clip in clips:
                clip.input_color_space = profile_id

        self._apply(clips, "camera", "Change camera input", mutate)

    def _on_frames_edit(self, which: str) -> None:
        clip = self._clip
        if clip is None or self._loading:
            return
        first, last = self.in_spin.value(), self.out_spin.value()
        if first and last and last < first:
            # Keep Out at or after In: the edited box wins, the other follows it.
            follower = self.out_spin if which == "in" else self.in_spin
            value = first if which == "in" else last
            follower.blockSignals(True)
            follower.setValue(value)
            follower.blockSignals(False)
            first, last = self.in_spin.value(), self.out_spin.value()
        in_frame = first - 1 if first else None
        out_frame = last - 1 if last else None

        def mutate() -> None:
            clip.in_frame, clip.out_frame = in_frame, out_frame

        self._apply([clip], "frames", "Change frame range", mutate)

    def _on_hint_frame_edit(self) -> None:
        clip = self._clip
        if clip is None or self._loading:
            return
        value = self.hint_spin.value()
        hint_frame = value - 1 if value else None

        def mutate() -> None:
            clip.hint_frame = hint_frame

        self._apply([clip], "hint_frame", "Change hint frame", mutate)

    def _set_from_viewer(self, spin: QSpinBox) -> None:
        index = self.current_frame_provider() if self.current_frame_provider else None
        if index is not None and self._clip is not None:
            spin.setValue(int(index) + 1)
