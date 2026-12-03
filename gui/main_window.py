"""Main window: queue on the left, viewer in the middle, settings on the right."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys
import time
import zlib

from PySide6.QtCore import QSettings, QSignalBlocker, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QIcon, QKeySequence, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from corridorkey.outputs import OWNER_FILE

from .clip_box import ClipBox
from .clip_list import ClipList
from .clips import (
    DONE,
    QUEUED,
    FAILED,
    RUNNING,
    STOPPED,
    VIDEO_EXTS,
    Clip,
    discover,
    find_outputs,
    output_dir_for,
)
from .command import GLOBAL_FIELDS, JobSettings, resolve_settings
from .frames import FrameLoader
from .gpu import GpuMonitor
from .runner import QueueRunner
from .resolve_engine import ResolveEngine
from .settings_panel import SettingsPanel
from .session import QueueSession, SessionState, export_queue_file, load_queue_file
from .job_process import job_paths, try_job_lock, read_receipt
from .theme import font, icon_path, panel_title
from .viewer import ViewerPanel

CLIP_FILTER = (f"Clips ({' '.join('*' + ext for ext in sorted(VIDEO_EXTS))});;"
               "All files (*)")
QUEUE_FILTER = "CorridorKey queue (*.json *.txt);;All files (*)"


@dataclass
class _ClipState:
    """Everything an undo step may change on one clip."""
    settings: JobSettings | None
    hint_kind: str
    hint_path: Path | None
    input_color_space: str
    in_frame: int | None
    out_frame: int | None
    hint_frame: int | None = None


def _capture(clip: Clip) -> _ClipState:
    return _ClipState(clip.settings.copy() if clip.settings is not None else None,
                      clip.hint_kind, clip.hint_path, clip.input_color_space,
                      clip.in_frame, clip.out_frame, clip.hint_frame)


def _reinstate(clip: Clip, state: _ClipState) -> None:
    clip.settings = state.settings.copy() if state.settings is not None else None
    clip.hint_kind, clip.hint_path = state.hint_kind, state.hint_path
    clip.input_color_space = state.input_color_space
    clip.in_frame, clip.out_frame = state.in_frame, state.out_frame
    clip.hint_frame = state.hint_frame


@dataclass
class _Snapshot:
    defaults: JobSettings
    clips: dict  # Clip -> _ClipState


class EditCommand(QUndoCommand):
    """One undoable edit: before/after snapshots of the defaults and the affected
    clips. Consecutive edits of the same control on the same clips merge, so a
    slider drag is one step."""
    MERGE_WINDOW = 1.5  # seconds

    def __init__(self, window: "MainWindow", control: str, text: str,
                 before: _Snapshot, after: _Snapshot):
        super().__init__(text)
        self.window, self.control = window, control
        self.before, self.after = before, after
        self._pushed = False
        self._stamp = time.monotonic()

    def id(self) -> int:
        return zlib.crc32(self.control.encode()) & 0x7FFFFFFF

    def redo(self) -> None:
        if not self._pushed:  # the edit was already applied when it was recorded
            self._pushed = True
            return
        self.window._apply_snapshot(self.after)

    def undo(self) -> None:
        self.window._apply_snapshot(self.before)

    def mergeWith(self, other) -> bool:
        if (not isinstance(other, EditCommand) or other.control != self.control
                or set(other.after.clips) != set(self.after.clips)
                or other._stamp - self._stamp > self.MERGE_WINDOW):
            return False
        self.after = other.after
        self._stamp = other._stamp
        self.setText(other.text())
        return True


class MainWindow(QMainWindow):
    def __init__(self, session_path: Path | None = None):
        super().__init__()
        self.session = QueueSession(session_path)
        self.session.acquire_lock()
        try:
            saved_session_exists = self.session.path.exists()
            saved = self.session.load()
        except Exception:
            self.session.close()
            raise
        self._restoring_session = True
        self._active_job = saved.active_job
        self._waiting_for_job = False
        self._saved_statuses = {}
        self._session_error = ""
        if sys.platform.startswith("linux"):
            title = "CorridorKey 2.0 · Community Linux build"
        elif sys.platform == "darwin":
            title = "CorridorKey 2.0 · Community Mac build"
        else:
            title = "CorridorKey 2.0"
        self.setWindowTitle(title)
        self.resize(1480, 900)
        self.setAcceptDrops(True)
        self._counts: Counter[str] = Counter()

        self.undo_stack = QUndoStack(self)
        self.undo_stack.setUndoLimit(200)
        self.loader = FrameLoader(self)
        self.runner = QueueRunner(self)
        self.engine = ResolveEngine(self)
        self.gpu = GpuMonitor(self)
        self.queue = ClipList()
        self.viewer = ViewerPanel(self.loader)
        self.clip_box = ClipBox()
        self.settings = SettingsPanel()
        self.settings.edit_handler = self._record_edit
        self.clip_box.edit_handler = self._record_edit
        self.clip_box.current_frame_provider = self._viewer_frame
        self.viewer.set_live_preview(self._live_params, lambda: self.engine.ready,
                                     self._request_engine_for_preview)
        if sys.platform == "win32":
            self.viewer.live_button.hide()
        self.log = QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setPlaceholderText("infer.py output appears here.")
        self.log.setFont(font(12, mono=True))

        self.setCentralWidget(self._build())
        self._connect()
        self._restore()
        if saved_session_exists:
            self.settings.load(saved.settings)
        self.queue.add(saved.clips)
        for clip in saved.clips:
            if str(clip.source) in saved.selected_sources:
                self.queue._items[clip].setSelected(True)
        self._show_selection()
        self._restoring_session = False
        self.runner.session_path = self.session.path
        self.runner.before_start = self._save_before_start
        self._recovery_timer = QTimer(self)
        self._recovery_timer.setInterval(1000)
        self._recovery_timer.timeout.connect(self._recover_job)
        self._recover_job()
        self._save_session()
        if saved.clips and not self._waiting_for_job:
            self.status.setText("Queue restored. Run queue continues pending clips; completed clips are skipped.")

    def _header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("appHeader")
        header.setFixedHeight(44)
        row = QHBoxLayout(header)
        row.setContentsMargins(14, 0, 14, 0)
        row.setSpacing(10)
        glyph = QLabel()
        glyph.setPixmap(QIcon(icon_path("glyph")).pixmap(QSize(22, 22)))
        wordmark = QLabel("CORRIDORKEY")
        wordmark.setObjectName("wordmark")
        wordmark.setFont(font(13, QFont.Weight.Black, 2.6))
        badge = QLabel("2.0")
        badge.setObjectName("badge")
        badge.setFont(font(11, QFont.Weight.Bold))
        row.addWidget(glyph, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(wordmark, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addSpacing(8)
        self.undo_button = QPushButton("Undo")
        self.redo_button = QPushButton("Redo")
        for button, step in ((self.undo_button, self.undo_stack.undo),
                             (self.redo_button, self.undo_stack.redo)):
            button.setEnabled(False)
            button.clicked.connect(step)
            row.addWidget(button)
        self.undo_stack.canUndoChanged.connect(self.undo_button.setEnabled)
        self.undo_stack.canRedoChanged.connect(self.redo_button.setEnabled)
        self.undo_stack.undoTextChanged.connect(
            lambda text: self.undo_button.setToolTip(f"Undo {text}" if text else "Nothing to undo"))
        self.undo_stack.redoTextChanged.connect(
            lambda text: self.redo_button.setToolTip(f"Redo {text}" if text else "Nothing to redo"))
        row.addStretch(1)
        self.check_button = QPushButton("System check")
        self.check_button.setToolTip("Check the GPU, ffmpeg, model files and disk space, "
                                     "and create a support file.")
        self.check_button.clicked.connect(self.show_system_check)
        row.addWidget(self.check_button)
        self.engine_status = QLabel("Single-frame OFX · temporal keying in the queue")
        self.engine_status.setObjectName("subtle")
        self.engine_button = QPushButton("Start OFX engine")
        self.engine_button.setToolTip("Start the persistent single-frame engine for the Resolve OFX plugin. "
                                      "To render clips from this window, use Run queue below.")
        if sys.platform.startswith(("linux", "darwin")):
            row.addWidget(self.engine_status)
            row.addWidget(self.engine_button)
        return header

    def _build(self) -> QWidget:
        left = QWidget()
        left.setObjectName("sidePanel")
        left.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        column = QVBoxLayout(left)
        column.setContentsMargins(12, 12, 10, 10)
        column.setSpacing(8)
        column.addWidget(panel_title("Queue"))
        column.addWidget(self.queue, 1)
        buttons = QHBoxLayout()
        for text, slot in (("Add clips…", self.browse_clips), ("Add folder…", self.browse_folder),
                           ("Remove", self.queue.remove_selected)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        column.addLayout(buttons)
        files = QHBoxLayout()
        self.import_queue_button = QPushButton("Load queue…")
        self.import_queue_button.setToolTip("Replace the queue and render settings from a saved JSON text file.")
        self.import_queue_button.clicked.connect(self.import_queue)
        self.export_queue_button = QPushButton("Export queue…")
        self.export_queue_button.setToolTip("Save clip order, hints, camera profiles, settings and statuses as JSON text.")
        self.export_queue_button.clicked.connect(self.export_queue)
        files.addWidget(self.import_queue_button)
        files.addWidget(self.export_queue_button)
        column.addLayout(files)

        right = QWidget()
        right.setObjectName("sidePanel")
        right.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        column = QVBoxLayout(right)
        column.setContentsMargins(14, 12, 8, 0)
        column.setSpacing(0)
        column.addWidget(panel_title("Inspector"))
        column.addWidget(self.clip_box)
        column.addWidget(self.settings, 1)

        self.split = QSplitter(Qt.Orientation.Horizontal)
        for widget in (left, self.viewer, right):
            self.split.addWidget(widget)
        self.split.setStretchFactor(1, 1)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(1)
        self.split.setSizes([340, 760, 380])

        self.vsplit = QSplitter(Qt.Orientation.Vertical)
        self.vsplit.addWidget(self.split)
        self.vsplit.addWidget(self.log)
        self.vsplit.setStretchFactor(0, 1)
        self.vsplit.setHandleWidth(1)
        self.vsplit.setSizes([760, 140])

        bar = QFrame()
        bar.setObjectName("runBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 8, 14, 8)
        row.setSpacing(10)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(200)
        self.status = QLabel("Ready · drop clips to begin.")
        self.status.setObjectName("muted")
        self.gpu_label = QLabel()
        self.gpu_label.setObjectName("subtle")
        self.gpu_label.setText(self.gpu.status_text())
        self.log_toggle = QToolButton()
        self.log_toggle.setText("Log")
        self.log_toggle.setCheckable(True)
        self.log_toggle.setChecked(True)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("danger")
        self.stop_button.setEnabled(False)
        self.run_button = QPushButton("Run queue")
        self.run_button.setObjectName("primary")
        row.addWidget(self.progress)
        row.addWidget(self.status, 1)
        row.addWidget(self.gpu_label)
        row.addSpacing(6)
        for widget in (self.log_toggle, self.stop_button, self.run_button):
            row.addWidget(widget)

        central = QWidget()
        column = QVBoxLayout(central)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self._header())
        column.addWidget(self.vsplit, 1)
        column.addWidget(bar)
        return central

    def _connect(self) -> None:
        self.queue.itemSelectionChanged.connect(self._show_selection)
        self.queue.open_folder.connect(self.open_output_folder)
        self.viewer.open_folder.connect(self.open_output_folder)
        self.viewer.restore_take_requested.connect(self._restore_take)
        self.clip_box.edited.connect(self.queue.refresh)
        self.clip_box.edited.connect(lambda _clip: self._show_selection())
        self.settings.changed.connect(self._show_selection)
        self.settings.copy_to_all_requested.connect(self.copy_settings_to_all)
        self.settings.reset_requested.connect(self.reset_settings)
        self.settings.make_default_requested.connect(self.make_settings_default)
        self.queue.changed.connect(self._save_session)
        self.queue.itemSelectionChanged.connect(self._save_session)
        self.clip_box.edited.connect(lambda _clip: self._save_session())
        self.settings.changed.connect(self._save_session)
        self.runner.clip_started.connect(self._on_clip_started)
        self.runner.clip_changed.connect(self._on_clip_changed)
        self.runner.log.connect(self.log.appendPlainText)
        self.runner.finished.connect(self._on_run_finished)
        self.engine.log.connect(self.log.appendPlainText)
        self.engine.changed.connect(self._engine_changed)
        self.engine_button.clicked.connect(self._toggle_engine)
        self.gpu.changed.connect(self.gpu_label.setText)
        self.log_toggle.toggled.connect(self.log.setVisible)
        self.run_button.clicked.connect(self.run_queue)
        self.stop_button.clicked.connect(self.runner.stop)
        undo = self.undo_stack.createUndoAction(self, "Undo")
        redo = self.undo_stack.createRedoAction(self, "Redo")
        undo.setShortcut(QKeySequence(QKeySequence.StandardKey.Undo))
        redo.setShortcuts([QKeySequence(QKeySequence.StandardKey.Redo),
                           QKeySequence("Ctrl+Shift+Z")])
        self.addActions([undo, redo])
        self.undo_action, self.redo_action = undo, redo
        add = QShortcut(QKeySequence(QKeySequence.StandardKey.Open), self)
        add.activated.connect(self.browse_clips)
        remove = QShortcut(QKeySequence(QKeySequence.StandardKey.Delete), self.queue)
        remove.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        remove.activated.connect(self.queue.remove_selected)

    def add_paths(self, paths: list[Path]) -> None:
        if not paths:
            return
        found = [clip for path in paths for clip in discover(path)]
        for clip in found:
            # Each clip owns a copy of the defaults from the moment it is added.
            if clip.settings is None:
                clip.settings = resolve_settings(None, self.settings.defaults())
        added = self.queue.add(found)
        if added:
            self.status.setText(f"Added {len(added)} clip{'s' if len(added) != 1 else ''}.")
            if not self.queue.selected_clips():
                self.queue.select(added[0])
        elif found:
            self.status.setText("Those clips are already in the queue.")
        else:
            self.status.setText(f"No clips found in {paths[0].name}.")

    def browse_clips(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Add clips", self._last_dir(), CLIP_FILTER)
        if files:
            self._remember_dir(Path(files[0]).parent)
            self.add_paths([Path(f) for f in files])

    def browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Add a frame folder or a folder of clips", self._last_dir())
        if folder:
            self._remember_dir(Path(folder).parent)
            self.add_paths([Path(folder)])

    def open_output_folder(self, clip: Clip) -> None:
        folder = self._output_dir(clip)
        if folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        else:
            self.status.setText(f"{clip.name} has no output folder yet.")

    def _queue_snapshot(self) -> SessionState:
        return SessionState(
            self.queue.clips(), self.settings.defaults(),
            [str(clip.source) for clip in self.queue.selected_clips()], self._active_job)

    def export_queue(self) -> None:
        folder = QSettings().value("window/queueDir", self._last_dir())
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export queue as text", str(Path(folder) / "CorridorKey-queue.json"), QUEUE_FILTER)
        if not filename:
            return
        path = Path(filename)
        # User exports must never replace the running session or its job lease.
        reserved = (self.session.path, Path(str(self.session.path) + ".lock"),
                    *job_paths(self.session.path), self.session.path.with_suffix(".render.log"))
        try:
            if path.resolve() in {item.resolve() for item in reserved}:
                raise ValueError("Choose a different file; this one is used by the live queue.")
            export_queue_file(path, self._queue_snapshot())
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Could not export queue", str(exc))
            return
        QSettings().setValue("window/queueDir", str(path.parent))
        self.status.setText(f"Exported {len(self.queue.clips())} clips to {path.name}.")

    def _queue_import_busy(self) -> bool:
        return self.runner.is_running() or self._waiting_for_job or self._active_job is not None

    def import_queue(self) -> None:
        if self._queue_import_busy():
            self.status.setText("Stop the current render before loading a different queue.")
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load queue", QSettings().value("window/queueDir", self._last_dir()), QUEUE_FILTER)
        if not filename:
            return
        path = Path(filename)
        try:
            state = load_queue_file(path)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Could not load queue", str(exc))
            return
        if self.queue.clips():
            answer = QMessageBox.question(
                self, "Replace queue?",
                f"Replace the current {len(self.queue.clips())} clips and render settings "
                f"with {len(state.clips)} clips from {path.name}?\n"
                "Media and rendered files will stay on disk. Rendering will not start automatically.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes:
                return
        # Dialogs run a nested event loop: recheck before changing the queue.
        if self._queue_import_busy():
            self.status.setText("Stop the current render before loading a different queue.")
            return
        lease = try_job_lock(self.session.path)
        if lease is None:
            self._recover_job()
            return
        try:
            # Persist the validated replacement before exposing it in the UI.
            # A read/write failure leaves the current list and settings intact.
            self.session.save(state)
            self._restoring_session = True
            try:
                with QSignalBlocker(self.settings), QSignalBlocker(self.queue):
                    self.settings.load(state.settings)
                    self.queue.replace_clips(state.clips, state.selected_sources)
                self._active_job = None
                self._saved_statuses = {clip: clip.status for clip in state.clips}
                self._session_error = ""
            finally:
                self._restoring_session = False
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Could not load queue", str(exc))
            return
        finally:
            lease.unlock()
        self._counts.clear()
        self.progress.setValue(0)
        self.undo_stack.clear()
        self._show_selection(force_settings=True)
        QSettings().setValue("window/queueDir", str(path.parent))
        missing = sum(not clip.source.exists() or
                      (clip.hint_path is not None and not clip.hint_path.exists()) for clip in state.clips)
        message = f"Loaded {len(state.clips)} clips. Run queue continues pending clips."
        if missing:
            message += f" {missing} clips have unavailable media or hints; reconnect their drive before rendering."
        self.status.setText(message)

    def _output_dir(self, clip: Clip) -> Path:
        settings = self.settings.settings()  # output_parent is app-level, shown as the default
        target = clip.output_dir or output_dir_for(clip, settings.output_parent)
        if find_outputs(clip, target):
            return target
        # Keep old flat renders readable; new work uses the source-owned root.
        parent = Path(settings.output_parent) if settings.output_parent else clip.path.parent
        legacy = parent / f"out_{clip.path.stem}"
        if settings.output_parent and not (legacy / OWNER_FILE).is_file():
            # Old shared folders have no source identity. A same-named clip
            # elsewhere could own these pixels, so don't attach them to this
            # clip merely because its output root is currently empty.
            return target
        return legacy if find_outputs(clip, legacy) else target

    def _outputs(self, clip: Clip | None) -> dict[str, Path]:
        if clip is None:
            return {}
        return find_outputs(clip, self._output_dir(clip))

    def _show_selection(self, force_settings: bool = False) -> None:
        clips = self.queue.selected_clips()
        self.clip_box.set_clips(clips)
        clip = clips[0] if clips else None
        self.settings.set_targets(clips, force=force_settings)
        self.settings.set_sequence_source(clip.is_frames if clip is not None else None)
        self.settings.set_camera_profile_selected(
            bool(clips) and any(item.input_color_space != "legacy" for item in clips),
            video=bool(clips) and any(not item.is_frames for item in clips))
        settings = self.settings.settings()
        self.viewer.set_sequence_fps(settings.frame_dir_fps)
        self.viewer.set_cutout_linear(settings.cutout_linear)
        self.viewer.set_input_range(settings.input_range)
        self.viewer.set_display_mapping(settings.display_mapping)
        self.viewer.set_clip(clip, self._outputs(clip), self._output_dir(clip) if clip else None)
        self._update_estimate()

    def _restore_take(self, clip: Clip, root: Path, take_id: str) -> None:
        from corridorkey.outputs import restore_take
        if clip.status == RUNNING:
            self.status.setText("Stop the clip before switching its take.")
            return
        try:
            restore_take(root, clip.source, clip.name, take_id, self.settings.defaults().keep_takes)
        except Exception as exc:
            self.status.setText(f"Could not restore take: {exc}")
            return
        self.viewer.show_current_take()
        self._show_selection()
        self.status.setText("Take restored as the current output.")

    def _clip_settings(self, clip: Clip) -> JobSettings:
        return resolve_settings(clip.settings, self.settings.defaults())

    def _update_estimate(self) -> None:
        clips = self.queue.selected_clips()
        if len(clips) != 1:
            self.clip_box.set_estimate("")
            return
        from .estimate import clip_estimate, summary_text
        clip = clips[0]
        settings = self._clip_settings(clip)
        destination = output_dir_for(clip, settings.output_parent)
        self.clip_box.set_estimate(summary_text(clip_estimate(clip, settings), destination,
                                                settings.auto_vram, settings.keep_takes))

    def _live_params(self) -> dict:
        clips = self.queue.selected_clips()
        settings = self._clip_settings(clips[0]) if clips else self.settings.defaults()
        return dict(despill=settings.despill_strength, despill_color=settings.despill_color,
                    despill_method=settings.despill_method, model_scale=settings.model_scale,
                    low_memory=not settings.auto_vram and settings.low_vram)

    def _request_engine_for_preview(self) -> None:
        # The queue owns the GPU while it renders; the engine restarts afterwards.
        if self.runner.is_running() or self.engine.proc is not None:
            return
        self.log.appendPlainText("Starting the OFX engine for frame preview.")
        self.engine.start()

    def _check_disk_space(self, clips: list[Clip]) -> bool:
        """Warn before a run whose estimated outputs exceed free disk space."""
        from .estimate import clip_estimate, disk_shortfalls, format_bytes
        items = []
        for clip in clips:
            settings = self._clip_settings(clip)
            estimate = clip_estimate(clip, settings)
            if estimate is not None:
                items.append((output_dir_for(clip, settings.output_parent), estimate["disk_bytes"]))
        short = disk_shortfalls(items)
        if not short:
            return True
        lines = "\n".join(f"{path}: needs ≈ {format_bytes(needed)}, {format_bytes(free)} free"
                          for path, needed, free in short)
        answer = QMessageBox.warning(
            self, "Not enough disk space?",
            "The estimated output size of the pending clips exceeds the free space:\n\n"
            f"{lines}\n\nEstimates are approximate. Start the queue anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    # --- undoable edits ---------------------------------------------------------

    def _viewer_frame(self) -> int | None:
        """The viewer's current 0-based frame, or None when no media is shown."""
        return self.viewer.source_frame() if self.viewer._count else None

    def _snapshot(self, clips) -> _Snapshot:
        return _Snapshot(self.settings.defaults(), {clip: _capture(clip) for clip in clips})

    def _record_edit(self, clips, control: str, text: str, mutate) -> None:
        """Run ``mutate`` (which changes the defaults and/or ``clips``) and put the
        change on the undo stack. Running clips are never touched."""
        clips = [clip for clip in clips if clip.status != RUNNING]
        before = self._snapshot(clips)
        mutate()
        after = self._snapshot(clips)
        if before.defaults == after.defaults and before.clips == after.clips:
            return
        self.undo_stack.push(EditCommand(self, control, text, before, after))

    def _apply_snapshot(self, snap: _Snapshot) -> None:
        self.settings.set_defaults(snap.defaults)
        for clip, state in snap.clips.items():
            if clip.status == RUNNING:
                continue  # a running clip's settings are frozen
            _reinstate(clip, state)
            self.queue.refresh(clip)
        self._show_selection(force_settings=True)
        self._save_session()

    def copy_settings_to_all(self) -> None:
        """Give every clip that is not running the settings shown in the panel."""
        shown = resolve_settings(self.settings.settings(), self.settings.defaults())
        clips = [clip for clip in self.queue.clips() if clip.status != RUNNING]

        def mutate() -> None:
            for clip in clips:
                clip.settings = shown.copy()

        self._record_edit(clips, "copy-all", "Copy settings to all clips", mutate)
        self._after_bulk_edit(f"Copied settings to {len(clips)} clip{'s' if len(clips) != 1 else ''}.")

    def reset_settings(self) -> None:
        """Selected clips go back to the defaults; with no selection the defaults
        themselves return to the factory values."""
        targets = self.settings.editable_targets()
        current = self.settings.defaults()

        def mutate() -> None:
            if targets:
                for clip in targets:
                    clip.settings = resolve_settings(None, current)
            else:
                fresh = JobSettings(**{name: getattr(current, name) for name in GLOBAL_FIELDS})
                self.settings.set_defaults(fresh)

        self._record_edit(targets, "reset", "Reset settings", mutate)
        self._after_bulk_edit("Settings reset.")

    def make_settings_default(self) -> None:
        shown = resolve_settings(self.settings.settings(), self.settings.defaults())

        def mutate() -> None:
            self.settings.set_defaults(shown)

        self._record_edit([], "make-default", "Set as defaults", mutate)
        self._after_bulk_edit("These settings are now the defaults for new clips.")

    def _after_bulk_edit(self, message: str) -> None:
        for clip in self.queue.clips():
            self.queue.refresh(clip)
        self._show_selection(force_settings=True)
        self._save_session()
        self.status.setText(message)

    def run_queue(self) -> None:
        if self.runner.is_running():
            return
        self._recover_job()
        if self._waiting_for_job or self._session_error:
            return
        if self.queue.next_queued() is None:
            self.status.setText("Nothing pending. To rerender a clip, right-click it and choose Run again.")
            return
        from corridorkey.outputs import source_identity, validate_destination
        settings = self.settings.defaults()
        destinations = {}
        try:
            for clip in self.queue.clips():
                if clip.status != QUEUED:
                    continue
                if not clip.source.exists():
                    raise FileNotFoundError(f"Source unavailable: {clip.source}. Reconnect its drive before continuing.")
                if clip.hint_path is not None and not clip.hint_path.exists():
                    raise FileNotFoundError(f"Hint unavailable: {clip.hint_path}")
                destination = output_dir_for(clip, settings.output_parent).resolve()
                identity = source_identity(clip.source)["id"]
                if destination in destinations and destinations[destination] != identity:
                    raise ValueError(f"Clips share an output directory: {destination}")
                validate_destination(destination, clip.source)
                destinations[destination] = identity
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        if not self._check_disk_space([clip for clip in self.queue.clips() if clip.status == QUEUED]):
            self.status.setText("Queue not started: free disk space or change the output format.")
            return
        self._engine_paused = self.engine.proc is not None
        if self._engine_paused:
            msg = "OFX engine paused while the queue renders; it will restart afterwards."
            self.log.appendPlainText(msg)
            self.engine.stop()
            self.engine_status.setText(msg)
        self.engine_button.setEnabled(False)
        self._counts.clear()
        self.loader.release()
        self.run_button.setEnabled(False)
        self.import_queue_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        # Settings stay editable while rendering; each clip reads the current
        # defaults when it starts and a running clip's own settings are locked.
        self.runner.start(self.queue.next_queued, self.settings.defaults)

    def _on_clip_started(self, clip: Clip) -> None:
        if clip in self.queue.selected_clips():
            self._show_selection()

    def _on_clip_changed(self, clip: Clip) -> None:
        self.queue.refresh(clip)
        if self._saved_statuses.get(clip) != clip.status:
            if clip.status in (DONE, FAILED, STOPPED):
                self._active_job = None
            self._save_session()
        selected = clip in self.queue.selected_clips()
        if clip.status == RUNNING:
            self.progress.setValue(int(clip.progress * 1000))
            self.status.setText(f"{clip.name} · {clip.detail}")
            return
        self._counts[clip.status] += 1
        if clip.status == FAILED:
            self.status.setText(f"{clip.name} failed: {clip.detail}")
            self.log_toggle.setChecked(True)
        if selected:
            self._show_selection()
            if clip.status == DONE:
                for view in ("checker", "alpha", "fg"):
                    if self.viewer.has_view(view):
                        self.viewer.show_view(view)
                        break

    def _on_run_finished(self) -> None:
        self.engine_button.setEnabled(True)
        if getattr(self, "_engine_paused", False):
            self._engine_paused = False
            if self.engine.proc is None:
                self.log.appendPlainText("Restarting the OFX engine.")
                self.engine.start()
        self.run_button.setEnabled(True)
        self.import_queue_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.progress.setValue(0)
        parts = [f"{self._counts[s]} {s.lower()}"
                 for s in (DONE, FAILED, STOPPED) if self._counts[s]]
        summary = "Run finished: " + ", ".join(parts) + "." if parts else "Run finished."
        timing = getattr(self.runner, "last_run_timing", "")
        self.status.setText(f"{summary} {timing}" if timing else summary)
        self.clip_box.refresh()

    def show_system_check(self) -> None:
        from .diagnostics import SystemCheckDialog
        dialog = SystemCheckDialog(self.settings.defaults().temp_dir, self.session.path.parent,
                                   self.log.toPlainText, self)
        dialog.exec()

    def _toggle_engine(self) -> None:
        if self.engine.proc is None:
            self.engine.start()
        else:
            self.engine.stop()

    def _engine_changed(self, message: str) -> None:
        self.engine_status.setText(message)
        self.engine_button.setText("Stop OFX engine" if self.engine.proc else "Start OFX engine")

    def report_error(self, text: str) -> None:
        self.log.appendPlainText(text)
        self.log_toggle.setChecked(True)
        self.status.setText("Something went wrong in the UI; the log has the details.")

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        self.add_paths(paths)
        event.acceptProposedAction()

    def _last_dir(self) -> str:
        return QSettings().value("window/lastDir", "")

    def _remember_dir(self, folder: Path) -> None:
        QSettings().setValue("window/lastDir", str(folder))

    def _restore(self) -> None:
        store = QSettings()
        if store.contains("window/geometry"):
            self.restoreGeometry(store.value("window/geometry"))
        for key, splitter in (("window/split", self.split), ("window/vsplit", self.vsplit)):
            if store.contains(key):
                splitter.restoreState(store.value(key))
        self.log_toggle.setChecked(store.value("window/log", "true") in (True, "true"))

    def _save_session(self, *, strict: bool = False) -> None:
        if self._restoring_session:
            return
        try:
            self.session.save(self._queue_snapshot())
            self._saved_statuses = {clip: clip.status for clip in self.queue.clips()}
            self._session_error = ""
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            message = f"Queue could not be saved: {exc}"
            if self._session_error != message:
                self.report_error(message)
            self._session_error = message
            if strict:
                raise

    def _save_before_start(self, active_job: dict) -> None:
        self._active_job = active_job
        self._save_session(strict=True)

    def _recover_job(self) -> None:
        if self.runner.is_running():
            return
        lease = try_job_lock(self.session.path)
        busy = lease is None
        self._waiting_for_job = busy
        self.run_button.setEnabled(not busy)
        self.engine_button.setEnabled(not busy)
        self.settings.setEnabled(not busy)
        self.queue.setEnabled(not busy)
        self.clip_box.setEnabled(not busy)
        self.import_queue_button.setEnabled(not busy and self._active_job is None)
        if busy:
            self.status.setText("The previous render is still running. Waiting before resuming the queue…")
            self._recovery_timer.start()
            return
        self._recovery_timer.stop()
        try:
            self._reconcile_job()
            self.import_queue_button.setEnabled(self._active_job is None)
        finally:
            lease.unlock()

    def _reconcile_job(self) -> None:
        """Reconcile receipts while holding the execution lock against late children."""
        if not self._active_job:
            return
        receipt = read_receipt(self.session.path, self._active_job["token"])
        clip = next((clip for clip in self.queue.clips()
                     if str(clip.source) == self._active_job.get("source")), None)
        if clip is not None and receipt.get("status") in ("done", "failed"):
            clip.status = DONE if receipt["status"] == "done" else FAILED
            clip.progress = 1.0 if clip.status == DONE else 0.0
            clip.detail = ("Completed after the previous window closed." if clip.status == DONE
                           else "Previous render failed; see the recovered log. Use Run again to retry.")
            self.queue.refresh(clip)
            log_path = self.session.path.with_suffix(".render.log")
            try:
                self.log.appendPlainText(log_path.read_text(encoding="utf-8")[-100000:])
            except OSError:
                pass
        # No matching completion receipt means the interrupted clip must rerun.
        # Clearing the token also rejects a late child that has not started yet.
        previous_job = self._active_job
        self._active_job = None
        try:
            self._save_session(strict=True)
        except (OSError, RuntimeError, ValueError, TypeError):
            self._active_job = previous_job
            self.run_button.setEnabled(False)
            self._recovery_timer.start()
            return
        self._show_selection()
        self.status.setText("Previous render finished. Run queue continues pending clips.")

    def closeEvent(self, event) -> None:
        if self.runner.is_running():
            answer = QMessageBox.question(
                self, "Stop keying?", "A clip is still being keyed. Stop it and quit?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.runner.stop()
        self._save_session()
        self._recovery_timer.stop()
        store = QSettings()
        store.setValue("window/geometry", self.saveGeometry())
        store.setValue("window/split", self.split.saveState())
        store.setValue("window/vsplit", self.vsplit.saveState())
        store.setValue("window/log", self.log_toggle.isChecked())
        self.loader.shutdown()
        self.viewer.shutdown()
        self.engine.stop()
        self.gpu.shutdown()
        self.session.close()
        event.accept()
