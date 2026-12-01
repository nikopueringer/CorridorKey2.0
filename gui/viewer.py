"""Frame viewer: the selected clip's input or any of its outputs, with a scrubber."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable
from corridorkey.outputs import OutputSnapshot, list_takes, output_metadata
from corridorkey.media_probe import positive_fps as _positive_fps

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPalette, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .clips import Clip
from .frames import FrameLoader
from .live_preview import LivePreviewClient, composite_over_checker, qimage_to_float_rgba
from .theme import LINE, TEXT, VIEWER_BG, font, icon_path
from corridorkey.display_mapping import PRESETS

VIEWS = (("input", "Input"), ("alpha", "Alpha"), ("fg", "Foreground"),
         ("cutout", "Cutout"), ("checker", "Checker"))
LIVE_VIEW = ("live", "Live key")
LIVE_TIP = ("Keys this single frame through the OFX engine (K). The preview has no temporal "
            "context and skips the clip's camera-profile conversion; the queue render is the reference.")
MODES = (("single", "Single"), ("wipe", "Wipe"), ("side", "Side by side"))
HANDLE_GRAB = 10.0  # px either side of the wipe line that grab it


def clamp_fraction(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def wipe_x(width: float, fraction: float) -> float:
    """Widget x of the wipe line."""
    return width * clamp_fraction(fraction)


def wipe_fraction(width: float, x: float) -> float:
    """Wipe position (0..1) for a mouse x in a widget of the given width."""
    return clamp_fraction(x / width) if width > 0 else 0.5


def near_wipe_line(width: float, fraction: float, x: float, grab: float = HANDLE_GRAB) -> bool:
    return abs(x - wipe_x(width, fraction)) <= grab


def normalize_mode(mode: str) -> str:
    return mode if mode in {key for key, _ in MODES} else "single"


def pick_compare_view(current: str, preferred: str, available) -> str:
    """The compare view to use: the preferred one if available, else Input."""
    available = list(available)
    if preferred in available:
        return preferred
    return "input" if "input" in available else (available[0] if available else current)


PLACEHOLDER = ("Drop clips or frame folders here. Select a clip, then click Run queue "
               "below to create output previews.")


class ImageView(QWidget):
    """One frame fitted to the widget. The wheel zooms at the cursor, dragging
    pans, double-click fits again."""

    zoom_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.placeholder = ""
        self._image = QImage()
        self._compare = QImage()
        self.mode = "single"
        self.wipe = 0.5
        self._wipe_drag = False
        self._zoom = 1.0          # relative to fit
        self._pan = QPointF()
        self._drag_from: tuple[QPointF, QPointF] | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 180)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMouseTracking(True)

    def set_mode(self, mode: str) -> None:
        mode = normalize_mode(mode)
        if mode != self.mode:
            self.mode = mode
            self._zoom, self._pan = 1.0, QPointF()
            self.update()
            self.zoom_changed.emit()

    def set_compare_image(self, image: QImage) -> None:
        self._compare = image
        self.update()

    def has_compare(self) -> bool:
        return not self._compare.isNull()

    def has_image(self) -> bool:
        return not self._image.isNull()

    def set_image(self, image: QImage) -> None:
        if image.isNull() or image.size() != self._image.size():
            self._zoom, self._pan = 1.0, QPointF()
        self._image = image
        self.update()
        self.zoom_changed.emit()

    def fit(self) -> None:
        self._zoom, self._pan = 1.0, QPointF()
        self.update()
        self.zoom_changed.emit()

    def actual_size(self) -> None:
        if self.has_image():
            self._zoom, self._pan = 1.0 / self._fit_scale(), QPointF()
            self.update()
            self.zoom_changed.emit()

    def scale(self) -> float:
        return self._fit_scale() * self._zoom

    def _fit_scale(self) -> float:
        if not self.has_image():
            return 1.0
        return min(self._cell_width() / self._image.width(), self.height() / self._image.height())

    def _cell_width(self) -> float:
        return self.width() / 2 if self.mode == "side" else float(self.width())

    def _image_rect(self, cell: int = 0) -> QRectF:
        """The frame's rectangle; side by side has two cells sharing zoom and pan."""
        s = self.scale()
        w, h = self._image.width() * s, self._image.height() * s
        cw = self._cell_width()
        return QRectF(cw * cell + cw / 2 + self._pan.x() - w / 2,
                      self.height() / 2 + self._pan.y() - h / 2, w, h)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(VIEWER_BG))
        if not self.has_image():
            painter.setPen(self.palette().color(QPalette.ColorRole.PlaceholderText))
            painter.drawText(self.rect().adjusted(24, 24, -24, -24),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                             self.placeholder)
            return
        # Smooth when shrinking; hard pixels when zoomed in, for checking edges.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale() < 2.0)
        if self.mode == "side":
            for cell, image in ((0, self._compare), (1, self._image)):
                painter.save()
                painter.setClipRect(QRectF(cell * self._cell_width(), 0, self._cell_width(), self.height()))
                if not image.isNull():
                    painter.drawImage(self._image_rect(cell), image)
                painter.restore()
            painter.setPen(QColor(LINE))
            painter.drawLine(self.width() // 2, 0, self.width() // 2, self.height())
            return
        painter.drawImage(self._image_rect(), self._image)
        if self.mode == "wipe":
            x = wipe_x(self.width(), self.wipe)
            if self.has_compare():
                painter.save()
                painter.setClipRect(QRectF(0, 0, x, self.height()))
                painter.drawImage(self._image_rect(), self._compare)
                painter.restore()
            painter.setPen(QColor("#ffffff"))
            painter.drawLine(round(x), 0, round(x), self.height())
            cy = self.height() // 2
            painter.setBrush(QColor("#ffffff"))
            painter.drawRoundedRect(QRectF(x - 5, cy - 14, 10, 28), 3, 3)

    def wheelEvent(self, event) -> None:
        if not self.has_image():
            return
        pos, before, old = event.position(), self._image_rect(), self.scale()
        if self.mode == "side" and pos.x() >= self._cell_width():
            pos = QPointF(pos.x() - self._cell_width(), pos.y())
        # Keep the image pixel under the cursor where it is.
        u, v = (pos.x() - before.x()) / old, (pos.y() - before.y()) / old
        self._zoom = min(64.0, max(0.1, self._zoom * 1.25 ** (event.angleDelta().y() / 120)))
        s = self.scale()
        self._pan = QPointF(pos.x() - u * s + self._image.width() * s / 2 - self._cell_width() / 2,
                            pos.y() - v * s + self._image.height() * s / 2 - self.height() / 2)
        self.update()
        self.zoom_changed.emit()

    def _grabs_wipe(self, event) -> bool:
        return self.mode == "wipe" and (
            near_wipe_line(self.width(), self.wipe, event.position().x())
            or bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._grabs_wipe(event):
            self._wipe_drag = True
            self.wipe = wipe_fraction(self.width(), event.position().x())
            self.update()
            return
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._drag_from = (event.position(), QPointF(self._pan))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        if self._wipe_drag:
            self.wipe = wipe_fraction(self.width(), event.position().x())
            self.update()
            return
        if self._drag_from is None:
            if self.mode == "wipe" and near_wipe_line(self.width(), self.wipe, event.position().x()):
                self.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.unsetCursor()
        if self._drag_from is not None:
            start, pan = self._drag_from
            self._pan = pan + (event.position() - start)
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._wipe_drag = False
        self._drag_from = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event) -> None:
        if self._grabs_wipe(event):
            self.wipe = 0.5
            self.update()
            return
        self.fit()


class ViewerPanel(QWidget):
    open_folder = Signal(object)  # Clip
    restore_take_requested = Signal(object, object, str)  # Clip, output root, take id

    def __init__(self, loader: FrameLoader, parent=None):
        super().__init__(parent)
        self.loader = loader
        self._clip: Clip | None = None
        self._takes: list[dict] = []
        self._take_id: str | None = None   # None = the current render
        self._current_outputs: dict[str, Path] = {}
        self._output_root: Path | None = None
        self._paths: dict[str, Path] = {}
        self._view = "input"
        self._index = 0
        self._count = 0
        self._fps = 24.0
        self._sequence_fps = 24.0
        self._cutout_linear = False
        self._input_range = "auto"
        self._input_profile = "legacy"
        self._output_profiles: dict[str, str] = {}
        self._output_transforms: dict[str, bool | str] = {}
        self._output_fps: dict[str, float | None] = {}
        self._output_starts: dict[str, int] = {}
        self._output_counts: dict[str, int] = {}
        self._manifest_native_fps: float | None = None
        self._input_fps: float | None = None
        self._display_transform = True
        self._display_mapping = "opendrt_base"
        self._waiting = False
        self._mode = "single"
        self._compare_view = "input"
        self._compare_loader: FrameLoader | None = None
        self._transport: list[QToolButton] = []
        self._live_provider: Callable[[], dict] | None = None
        self._live_ready: Callable[[], bool] = lambda: False
        self._live_start: Callable[[], None] = lambda: None
        self._live_engine_requested = False
        self._live_client: LivePreviewClient | None = None
        self._live_loader: FrameLoader | None = None
        self._live_image = QImage()       # composited result, valid for _live_key
        self._live_key: tuple | None = None
        self._live_pending: tuple | None = None   # key of an in-flight request
        self._live_fetching: int | None = None    # frame index being decoded for it
        self._live_started = 0.0
        self._input_image: tuple[int, QImage] | None = None

        self.setObjectName("viewerPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.image = ImageView()
        self.tabs = QButtonGroup(self)
        strip = QFrame()
        strip.setObjectName("tabStrip")
        strip_row = QHBoxLayout(strip)
        strip_row.setContentsMargins(2, 0, 2, 0)
        strip_row.setSpacing(0)
        for key, label in (*VIEWS, LIVE_VIEW):
            button = QToolButton()
            button.setText(label)
            button.setCheckable(True)
            button.setObjectName("viewTab")
            button.setFont(font(13, QFont.Weight.DemiBold))
            button.setProperty("view", key)
            self.tabs.addButton(button)
            strip_row.addWidget(button)
        self.tabs.buttonClicked.connect(lambda button: self.show_view(button.property("view")))
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(strip)
        top.addStretch(1)
        mode_strip = QFrame()
        mode_strip.setObjectName("tabStrip")
        mode_row = QHBoxLayout(mode_strip)
        mode_row.setContentsMargins(2, 0, 2, 0)
        mode_row.setSpacing(0)
        self.mode_buttons = QButtonGroup(self)
        for key, label in MODES:
            button = QToolButton()
            button.setText(label)
            button.setCheckable(True)
            button.setChecked(key == "single")
            button.setObjectName("viewTab")
            button.setFont(font(13, QFont.Weight.DemiBold))
            button.setProperty("mode", key)
            self.mode_buttons.addButton(button)
            mode_row.addWidget(button)
        self.mode_buttons.buttonClicked.connect(lambda b: self.set_mode(b.property("mode")))
        top.addWidget(mode_strip)
        self.compare_label = QLabel("vs")
        self.compare_label.setObjectName("subtle")
        self.compare_combo = QComboBox()
        self.compare_combo.setToolTip("The view compared against the current tab. "
                                      "Wipe: drag the line (or Shift+drag); double-click the line to centre it.")
        self.compare_combo.activated.connect(
            lambda _i: self.set_compare_view(self.compare_combo.currentData()))
        top.addWidget(self.compare_label)
        top.addWidget(self.compare_combo)
        self.compare_label.setVisible(False)
        self.compare_combo.setVisible(False)
        view_tools = QHBoxLayout()
        self.view_transform = QCheckBox("View transform")
        self.view_transform.setToolTip("Apply the selected camera decode and display mapping. "
                                       "This checkbox bypasses the Input preview only. Export scope is in settings.")
        self.view_transform.setChecked(True)
        self.view_transform.setVisible(False)
        self.view_transform.toggled.connect(self._set_view_transform)
        view_tools.addWidget(self.view_transform)
        self.live_button = QToolButton()
        self.live_button.setText("Preview key")
        self.live_button.setToolTip(LIVE_TIP)
        self.live_button.clicked.connect(self.preview_key)
        view_tools.addWidget(self.live_button)
        self.live_label = QLabel()
        self.live_label.setObjectName("subtle")
        self.live_label.setToolTip(LIVE_TIP)
        view_tools.addWidget(self.live_label)
        view_tools.addStretch(1)
        self.zoom_label = QLabel()
        self.zoom_label.setObjectName("subtle")
        view_tools.addWidget(self.zoom_label)
        for text, tip, slot in (("Fit", "Fit to the window (F, or double-click)", self.image.fit),
                                ("1:1", "Actual pixels", self.image.actual_size)):
            button = QToolButton()
            button.setText(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            view_tools.addWidget(button)
        self.folder_button = QToolButton()
        self.folder_button.setText("Open folder")
        self.folder_button.setToolTip("Open this clip's output folder")
        self.folder_button.clicked.connect(lambda: self._clip and self.open_folder.emit(self._clip))
        view_tools.addWidget(self.folder_button)
        self.take_label = QLabel("Take")
        self.take_label.setObjectName("subtle")
        self.take_combo = QComboBox()
        self.take_combo.setToolTip("Previous renders of this clip. Viewing a take is read-only.")
        self.take_combo.activated.connect(self._on_take_activated)
        self.take_button = QPushButton("Use this take")
        self.take_button.setToolTip("Make this take the clip's current output. "
                                    "The current render is kept as a take when takes are enabled.")
        self.take_button.clicked.connect(self._on_use_take)
        for widget in (self.take_label, self.take_combo, self.take_button):
            widget.setVisible(False)
            view_tools.addWidget(widget)

        self.play = self._icon_button("play", "Play / pause (Space)", self.toggle_play)
        transport = [self._icon_button("step-back", "Previous frame (←)", lambda: self.step(-1)),
                     self.play,
                     self._icon_button("step-forward", "Next frame (→)", lambda: self.step(1))]
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("scrubber")
        self.slider.valueChanged.connect(self._seek)
        self.frame_label = QLabel("–")
        self.frame_label.setObjectName("subtle")
        self.frame_label.setMinimumWidth(90)
        self.frame_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.metadata_label = QLabel()
        self.metadata_label.setObjectName("subtle")
        self.guidance_label = QLabel()
        self.guidance_label.setObjectName("subtle")
        bottom = QHBoxLayout()
        bottom.setSpacing(4)
        for button in transport:
            bottom.addWidget(button)
        bottom.addSpacing(8)
        bottom.addWidget(self.slider, 1)
        bottom.addSpacing(8)
        bottom.addWidget(self.frame_label)

        column = QVBoxLayout(self)
        column.setContentsMargins(10, 10, 10, 8)
        column.setSpacing(8)
        column.addLayout(top)
        column.addLayout(view_tools)
        column.addWidget(self.guidance_label)
        column.addWidget(self.metadata_label)
        column.addWidget(self.image, 1)
        column.addLayout(bottom)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._live_timer = QTimer(self)   # elapsed time while busy; param watch afterwards
        self._live_timer.setInterval(200)
        self._live_timer.timeout.connect(self._live_tick)
        loader.loaded.connect(self._on_loaded)
        loader.failed.connect(self._on_failed)
        if hasattr(loader, "count_corrected"):
            loader.count_corrected.connect(self._on_count_corrected)
        self.image.zoom_changed.connect(self._show_zoom)
        for key, slot in (("Space", self.toggle_play), ("Left", lambda: self.step(-1)),
                          ("Right", lambda: self.step(1)), ("F", self.image.fit),
                          ("K", self.preview_key)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
        self.stop()
        self.set_clip(None, {})

    def shutdown(self) -> None:
        self._live_timer.stop()
        if self._live_client is not None:
            self._live_client.shutdown()
        if self._live_loader is not None:
            self._live_loader.shutdown()
            self._live_loader = None
        if self._compare_loader is not None:
            self._compare_loader.shutdown()
            self._compare_loader = None

    @staticmethod
    def take_text(take: dict) -> str:
        first = next(iter(take["outputs"].values()), None)
        kind = ("" if first is None else "EXR" if first.name.endswith("_exr")
                else first.suffix.lstrip(".").upper())
        when = time.strftime("%d %b %H:%M", time.localtime(take.get("created") or 0))
        return " · ".join(part for part in ("Take", when, kind) if part)

    def _refresh_takes(self, clip: Clip | None, output_root: Path | None) -> dict | None:
        """List the clip's takes into the combo; returns the take being viewed, if any."""
        takes = []
        if clip is not None and output_root is not None:
            try:
                takes = list_takes(output_root, clip.source, clip.name)
            except Exception:
                takes = []
        self._takes = takes
        take = next((t for t in takes if t["id"] == self._take_id), None)
        if take is None:
            self._take_id = None
        self.take_combo.blockSignals(True)
        self.take_combo.clear()
        self.take_combo.addItem("Current", None)
        for item in takes:
            self.take_combo.addItem(self.take_text(item), item["id"])
        self.take_combo.setCurrentIndex(0 if take is None else self.take_combo.findData(take["id"]))
        self.take_combo.blockSignals(False)
        for widget in (self.take_label, self.take_combo, self.take_button):
            widget.setVisible(bool(takes))
        self.take_button.setEnabled(take is not None)
        return take

    def _on_take_activated(self, _index: int) -> None:
        self._take_id = self.take_combo.currentData()
        if self._clip is not None:
            self.set_clip(self._clip, self._current_outputs, self._output_root)

    def _on_use_take(self) -> None:
        if self._clip is not None and self._take_id and self._output_root is not None:
            self.restore_take_requested.emit(self._clip, self._output_root, self._take_id)

    def show_current_take(self) -> None:
        """Go back to viewing the current render (after a restore)."""
        self._take_id = None

    def set_clip(self, clip: Clip | None, outputs: dict[str, Path],
                 output_root: Path | None = None) -> None:
        """Show a clip. Calling it again for the same clip refreshes its outputs
        and keeps the frame and view."""
        source_index = self.source_frame() if clip is self._clip else 0
        if clip is not self._clip:
            self._take_id = None
            self.stop()
            self._index = 0
            self._input_fps = None
            self._input_image = None
            self.image.set_compare_image(QImage())
            self._live_invalidate(request=False)
        self._clip = clip
        self._current_outputs, self._output_root = outputs, output_root
        take = self._refresh_takes(clip, output_root)
        if take is not None:
            # An older take: its files are read without the current manifest's revision guard.
            outputs = OutputSnapshot(take["outputs"], take["metadata"], take["entries"])
        self._paths = {"input": clip.source, **outputs} if clip else {}
        self._input_profile = clip.input_color_space if clip else "legacy"
        self._output_profiles = {}
        self._output_transforms = {}
        self._output_fps = {}
        self._output_starts = {}
        self._output_counts = {}
        self._output_revisions = {}
        self._manifest_native_fps = None
        if clip and outputs:
            metadata, entries = output_metadata(clip.name, outputs, output_root)
            self._output_profiles = {
                key: value["profile"] for key, value in entries.items() if value.get("profile")}
            self._output_transforms = {
                key: value["view_transform"] for key, value in entries.items()
                if isinstance(value.get("view_transform"), str) and value["view_transform"] in PRESETS}
            self._output_fps = {
                key: _positive_fps(value.get("native_fps")) for key, value in entries.items()}
            self._output_starts = {
                key: value["start_frame"] for key, value in entries.items()
                if type(value.get("start_frame")) is int and value["start_frame"] >= 0}
            self._output_counts = {
                key: value["frame_count"] for key, value in entries.items()
                if type(value.get("frame_count")) is int and value["frame_count"] > 0}
            for key, value in entries.items():
                revision = value.get("revision") if isinstance(value, dict) else None
                if take is not None or not isinstance(revision, str) or not revision:
                    continue
                path = outputs.get(key)
                root = output_root
                if root is None and path is not None:
                    root = (path.parent.parent.parent
                            if path.parent.parent.name == ".corridorkey-renders"
                            else path.parent)
                if root is not None:
                    self._output_revisions[key] = (str(root), clip.name, key, revision)
            self._manifest_native_fps = _positive_fps(metadata.get("native_fps"))
        for button in self.tabs.buttons():
            key = button.property("view")
            if key == "live":
                button.setEnabled(self._live_available())
                button.setToolTip(LIVE_TIP)
                continue
            button.setEnabled(key in self._paths)
            button.setToolTip("" if key in self._paths or key == "input"
                              else "Click Run queue below to create this output preview")
        self.live_button.setEnabled(clip is not None)
        if self._view not in self._paths and not (self._view == "live" and self._live_available()):
            self._view = "input"
        self._index = max(0, source_index - self._output_starts.get(self._view, 0))
        self._check_tab()
        self._refresh_compare_choices()
        self.view_transform.setVisible(self._input_profile != "legacy" and self._view == "input")
        for widget in (self.folder_button, self.slider, *self._transport):
            widget.setEnabled(clip is not None)
        self.image.placeholder = PLACEHOLDER
        self.metadata_label.clear()
        self.guidance_label.setText(
            "Input preview · click Run queue below to generate output previews."
            if clip is not None and not outputs else "")
        if clip is None:
            self._count = 0
            self.frame_label.setText("–")
            self.image.set_image(QImage())
            self.image.set_compare_image(QImage())
            return
        self._request()

    def mode(self) -> str:
        return self._mode

    def compare_view(self) -> str:
        return self._compare_view

    def set_mode(self, mode: str) -> None:
        mode = normalize_mode(mode)
        self._mode = mode
        for button in self.mode_buttons.buttons():
            button.setChecked(button.property("mode") == mode)
        self.image.set_mode(mode)
        self.compare_label.setVisible(mode != "single")
        self.compare_combo.setVisible(mode != "single")
        if mode == "single":
            self.image.set_compare_image(QImage())
        elif self._clip is not None:
            self._request_compare()

    def set_compare_view(self, key: str) -> None:
        if key in self._paths or (key == "live" and self._live_available()):
            self._compare_view = key
            self._refresh_compare_choices()
            self.image.set_compare_image(QImage())
            if self._mode != "single":
                self._request_compare()

    def _refresh_compare_choices(self) -> None:
        available = [key for key, _ in VIEWS if key in self._paths]
        if self._live_available():
            available.append("live")
        self._compare_view = pick_compare_view(self._view, self._compare_view, available)
        self.compare_combo.blockSignals(True)
        self.compare_combo.clear()
        for key, label in (*VIEWS, LIVE_VIEW):
            if key in available:
                self.compare_combo.addItem(label, key)
        self.compare_combo.setCurrentIndex(max(0, self.compare_combo.findData(self._compare_view)))
        self.compare_combo.blockSignals(False)

    def set_sequence_fps(self, fps: float) -> None:
        self._sequence_fps = fps

    def set_cutout_linear(self, linear: bool) -> None:
        self._cutout_linear = linear

    def set_input_range(self, value: str) -> None:
        self._input_range = value

    def _set_view_transform(self, enabled: bool) -> None:
        self._display_transform = enabled
        if self._view == "input":
            self._request()

    def set_display_mapping(self, preset: str) -> None:
        if preset not in PRESETS and preset != "legacy":
            preset = "opendrt_base"
        changed = preset != self._display_mapping
        self._display_mapping = preset
        if changed and self._clip is not None and self._view == "input" and self._display_transform:
            self._request()

    def has_view(self, key: str) -> bool:
        return key in self._paths or (key == "live" and self._live_available())

    def source_frame(self) -> int:
        """Absolute source frame, including a rendered output's In point."""
        return self._index + self._output_starts.get(self._view, 0)

    def show_view(self, key: str) -> None:
        if key == "live":
            if self._live_available():
                self._view = "live"
                self._check_tab()
                self.view_transform.setVisible(False)
                self.image.set_image(self._live_image)
                if self._mode != "single":
                    self._request_compare()
            else:
                self._check_tab()
            return
        if key in self._paths:
            self._index = max(0, self.source_frame() - self._output_starts.get(key, 0))
            self._view = key
            self._check_tab()
            self.view_transform.setVisible(self._input_profile != "legacy" and key == "input")
            self._request()

    def step(self, delta: int) -> None:
        if self._clip is None or not self._count:
            return
        self.stop()
        self._index = max(0, min(self._count - 1, self._index + delta))
        self._request()

    def toggle_play(self) -> None:
        if self._timer.isActive():
            self.stop()
        elif self._clip is not None:
            self._timer.start(max(1, round(1000 / (self._fps or 24.0))))
            self.play.setIcon(QIcon(icon_path("pause")))

    def stop(self) -> None:
        self._timer.stop()
        self.play.setIcon(QIcon(icon_path("play")))

    def _icon_button(self, icon: str, tip: str, slot) -> QToolButton:
        button = QToolButton()
        button.setObjectName("iconButton")
        button.setIcon(QIcon(icon_path(icon)))
        button.setIconSize(QSize(16, 16))
        button.setToolTip(tip)
        button.clicked.connect(slot)
        self._transport.append(button)
        return button

    def _check_tab(self) -> None:
        for button in self.tabs.buttons():
            button.setChecked(button.property("view") == self._view)

    def _request(self) -> None:
        self._live_sync()
        if self._view == "live":
            if self._mode != "single":
                self._request_compare()
            return
        self._waiting = True
        self.loader.request(self._paths[self._view], self._index, **self._request_args(self._view))
        if self._mode != "single":
            self._request_compare()

    def _request_compare(self) -> None:
        """Ask the second loader for the compare view of the same frame. It has
        its own worker so it can never cancel or stale-drop the main request."""
        key = self._compare_view
        if key == "live" and self._live_available():
            self.image.set_compare_image(self._live_image)
            return
        if self._clip is None or key not in self._paths:
            return
        index = self._compare_index()
        self.image.set_compare_image(QImage())
        if index is None:
            return
        if self._compare_loader is None:
            self._compare_loader = type(self.loader)(self)
            self._compare_loader.loaded.connect(self._on_compare_loaded)
            self._compare_loader.failed.connect(self._on_compare_failed)
        self._compare_loader.request(self._paths[key], index, **self._request_args(key))

    def _compare_index(self) -> int | None:
        key = self._compare_view
        index = self.source_frame() - self._output_starts.get(key, 0)
        count = self._output_counts.get(key)
        if index < 0 or (count is not None and index >= count):
            return None
        return index

    def _request_args(self, view: str) -> dict:
        input_view = view == "input"
        profile_id = self._input_profile if input_view else self._output_profiles.get(view, "legacy")
        cutout_linear = self._cutout_linear
        if view == "cutout" and view in self._output_profiles:
            cutout_linear = profile_id == "linear_rec709"
        sequence_fps = self._sequence_fps
        if not input_view and self._paths[view].is_dir():
            sequence_fps = (self._output_fps.get(view) or
                            self._manifest_native_fps or self._input_fps or
                            self._sequence_fps)
        return dict(linear_float=view != "alpha",
                    cutout=view == "cutout",
                    sequence_fps=sequence_fps,
                    cutout_linear=cutout_linear,
                    profile_id=profile_id,
                    display_transform=((self._display_mapping if profile_id != "legacy" else True)
                                       if self._display_transform else False)
                                      if input_view else self._output_transforms.get(view, True),
                    input_range=self._input_range if input_view else "auto",
                    output_revision=None if input_view else self._output_revisions.get(view))

    def _on_compare_loaded(self, path: str, index: int, count: int, fps: float, image: QImage) -> None:
        current = self._paths.get(self._compare_view)
        if (self._mode == "single" or current is None or path != str(current)
                or index != self._compare_index()):
            return
        self.image.set_compare_image(image)

    def _on_compare_failed(self, path: str, message: str) -> None:
        current = self._paths.get(self._compare_view)
        if current is not None and path == str(current):
            self.image.set_compare_image(QImage())

    def _tick(self) -> None:
        if not self._waiting and self._count:
            self._index = (self._index + 1) % self._count
            self._request()

    def _seek(self, value: int) -> None:
        self._index = value
        self._request()

    def _current(self, path: str) -> bool:
        current = self._paths.get(self._view)
        return current is not None and path == str(current)

    def _on_loaded(self, path: str, index: int, count: int, fps: float, image: QImage) -> None:
        if not self._current(path):
            return
        self._waiting = False
        fps = _positive_fps(fps) or _positive_fps(self._fps) or 24.0
        fps_changed = fps != self._fps
        index_changed = index != self._index
        self._index, self._count, self._fps = index, count, fps
        if self._timer.isActive() and fps_changed:
            self._timer.start(max(1, round(1000 / (self._fps or 24.0))))
        if self._clip is not None and path == str(self._paths.get("input")):
            self._input_image = (index, image)
        if self._clip is not None and path == str(self._clip.source) and not self._clip.is_frames:
            self._input_fps = _positive_fps(fps)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, count - 1))
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        self.frame_label.setText(f"<span style='color:{TEXT}; font-weight:600'>{index + 1}</span>"
                                 f" / {count}")
        duration = count / fps if fps > 0 else 0.0
        self.metadata_label.setText(f"{image.width()} × {image.height()} · {fps:g} fps · "
                                    f"{count} frames · {duration:.2f} s")
        self.image.set_image(image)
        if index_changed and self._mode != "single":
            self._request_compare()

    def _on_count_corrected(self, path: str, count: int) -> None:
        if not self._current(path) or count <= 0:
            return
        self._count = count
        self._index = min(self._index, count - 1)
        self.slider.blockSignals(True)
        self.slider.setRange(0, count - 1)
        self.slider.setValue(self._index)
        self.slider.blockSignals(False)
        self.frame_label.setText(f"<span style='color:{TEXT}; font-weight:600'>{self._index + 1}</span>"
                                 f" / {count}")
        if self.image.has_image() and self._fps > 0:
            image = self.image._image
            duration = count / self._fps
            self.metadata_label.setText(f"{image.width()} × {image.height()} · {self._fps:g} fps · "
                                        f"{count} frames · {duration:.2f} s")

    def _on_failed(self, path: str, message: str) -> None:
        if not self._current(path):
            return
        self._waiting = False
        self.stop()
        self.image.placeholder = message
        self.image.set_image(QImage())

    def _show_zoom(self) -> None:
        zoom = f"{self.image.scale() * 100:.0f}%" if self.image.has_image() else ""
        self.zoom_label.setText(zoom)

    # -- live key preview -------------------------------------------------

    def set_live_preview(self, params_provider: Callable[[], dict],
                         engine_ready: Callable[[], bool],
                         request_engine_start: Callable[[], None]) -> None:
        """Wire the preview. params_provider returns despill, despill_color,
        despill_method, model_scale and low_memory. The viewer never starts the
        engine itself; it calls request_engine_start (once per outage)."""
        self._live_provider = params_provider
        self._live_ready = engine_ready
        self._live_start = request_engine_start

    def _live_available(self) -> bool:
        return self._live_key is not None and not self._live_image.isNull()

    def _live_params(self) -> tuple:
        try:
            params = dict(self._live_provider()) if self._live_provider else {}
        except Exception:
            params = {}
        return tuple(sorted((k, repr(v)) for k, v in params.items()))

    def _live_current_key(self) -> tuple:
        return (id(self._clip), self._index, self._live_params())

    def _live_sync(self) -> None:
        """Drop a pending or finished preview that no longer matches the frame."""
        clip, index = id(self._clip), self._index
        stale_pending = self._live_pending is not None and self._live_pending[:2] != (clip, index)
        stale_result = self._live_key is not None and self._live_key[:2] != (clip, index)
        fetching = self._live_fetching is not None and self._live_fetching != index
        if stale_pending or fetching:
            self._live_cancel()
        if stale_result:
            self._live_invalidate()

    def _live_cancel(self) -> None:
        if self._live_client is not None:
            self._live_client.cancel()
        self._live_pending = None
        self._live_fetching = None
        self.live_button.setEnabled(self._clip is not None)
        if not self._live_available():
            self._live_timer.stop()
            self.live_label.clear()

    def _live_invalidate(self, request: bool = True) -> None:
        """Forget the result (clip, frame or params changed)."""
        self._live_cancel()
        had = self._live_key is not None
        self._live_key = None
        self._live_image = QImage()
        self._live_timer.stop()
        if had:
            self.live_label.clear()
        if self._view == "live":
            self._view = "input"
            self._check_tab()
            self.view_transform.setVisible(self._input_profile != "legacy")
            if self._clip is not None and request:
                self._request()
        if self._compare_view == "live":
            self._compare_view = "input"
        for button in self.tabs.buttons():
            if button.property("view") == "live":
                button.setEnabled(False)
        self._refresh_compare_choices()
        if self._mode != "single" and had and self._clip is not None and request:
            self._request_compare()

    def preview_key(self) -> None:
        if self._clip is None or not self._count:
            return
        if self._live_provider is None:
            self._live_message("Live key preview is not available")
            return
        if not self._live_ready():
            if not self._live_engine_requested:
                self._live_engine_requested = True
                self._live_start()
            self._live_message("Start the OFX engine to preview")
            return
        self._live_engine_requested = False
        self.stop()
        # A trimmed output uses a local frame index. Decode the corresponding
        # source frame and keep live previews on the source's frame numbering.
        if self._view not in ("input", "live"):
            self.show_view("input")
        self._live_cancel()
        self._live_started = time.monotonic()
        self._live_timer.start()
        self._live_pending = (id(self._clip), self._index, self._live_params())
        self.live_button.setEnabled(False)
        self._live_message("Preview key: preparing frame…")
        cached = self._input_image
        if cached is not None and cached[0] == self._index and not cached[1].isNull():
            self._live_send(cached[1])
            return
        if self._live_loader is None:
            self._live_loader = type(self.loader)(self)
            self._live_loader.loaded.connect(self._on_live_input)
            self._live_loader.failed.connect(self._on_live_input_failed)
        self._live_fetching = self._index
        self._live_loader.request(self._paths["input"], self._index, **self._request_args("input"))

    def _on_live_input(self, path: str, index: int, count: int, fps: float, image: QImage) -> None:
        if (self._live_fetching is None or index != self._live_fetching
                or self._live_pending is None or path != str(self._paths.get("input"))):
            return
        self._live_fetching = None
        self._live_send(image)

    def _on_live_input_failed(self, path: str, message: str) -> None:
        if self._live_fetching is None or path != str(self._paths.get("input")):
            return
        self._live_fail(f"Preview key: cannot read the input frame ({message})")

    def _live_send(self, image: QImage) -> None:
        if self._live_client is None:
            self._live_client = LivePreviewClient(self)
            self._live_client.finished.connect(self._on_live_finished)
            self._live_client.failed.connect(self._live_fail)
        params = dict(self._live_provider())
        self._live_message("Preview key: keying…")
        self._live_client.request(qimage_to_float_rgba(image), linear=False, **{
            k: params[k] for k in ("despill", "despill_color", "despill_method",
                                    "model_scale", "low_memory") if k in params})

    def _on_live_finished(self, rgba) -> None:
        key, self._live_pending = self._live_pending, None
        if key is None or key[:2] != (id(self._clip), self._index):
            return
        self._live_timer.stop()
        elapsed = time.monotonic() - self._live_started
        self.live_button.setEnabled(self._clip is not None)
        self._live_image = composite_over_checker(rgba)
        self._live_key = key
        self._live_timer.start()  # watches params while the result is shown
        self._live_message(f"Live key · {elapsed:.1f} s")
        for button in self.tabs.buttons():
            if button.property("view") == "live":
                button.setEnabled(True)
        self._refresh_compare_choices()
        self.show_view("live")

    def _live_fail(self, message: str) -> None:
        self._live_pending = None
        self._live_fetching = None
        self._live_timer.stop()
        self.live_button.setEnabled(self._clip is not None)
        self._live_message(message if message.startswith("Preview key") else f"Preview key failed: {message}")

    def _live_message(self, text: str) -> None:
        self.live_label.setText(text)

    def _live_tick(self) -> None:
        if self._live_pending is not None:
            self._live_message(f"Preview key: keying… {time.monotonic() - self._live_started:.1f} s")
        elif self._live_key is not None and self._live_key[2] != self._live_params():
            self._live_invalidate()
