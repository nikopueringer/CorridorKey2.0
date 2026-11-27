"""System check and support file.

The check runs in a separate interpreter (the one that runs infer.py) so the
GUI process never imports torch. The subprocess prints one JSON document; this
module parses it into report lines and bundles it into a support zip.
"""
from __future__ import annotations

import json
import platform
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, Signal
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFileDialog, QLabel, QPlainTextEdit, QPushButton,
    QVBoxLayout,
)

from .command import ROOT, python_exe
from .theme import font

OK, WARN, ERROR = "ok", "warning", "error"
MARKERS = {OK: "[OK]   ", WARN: "[WARN] ", ERROR: "[FAIL] "}

# Runs under python_exe(); argv[1] = repo root, argv[2] = scratch dir, argv[3] = output dir.
CHECK_SCRIPT = r'''
import json, os, platform, shutil, subprocess, sys
from pathlib import Path
root, scratch, outdir = (Path(a) for a in sys.argv[1:4])
sys.path.insert(0, str(root))
items = []
def add(key, status, text):
    items.append({"key": key, "status": status, "text": text})
add("os", "ok", f"{platform.system()} {platform.release()} ({platform.machine()})")
add("python", "ok", f"Python {platform.python_version()} at {sys.executable}")
try:
    import torch
    parts = [f"torch {torch.__version__}"]
    status = "ok"
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        parts.append(f"CUDA: {p.name}, {p.total_memory / 2**30:.1f} GiB")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        parts.append("MPS available (Apple GPU)")
    else:
        parts.append("no GPU found; keying would run on the CPU")
        status = "warning"
    add("torch", status, ", ".join(parts))
except Exception as exc:
    add("torch", "error", f"torch could not be loaded: {exc}")
for tool in ("ffmpeg", "ffprobe"):
    exe = shutil.which(tool)
    if not exe:
        add(tool, "error", f"{tool} not found on PATH")
        continue
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=20).stdout
        add(tool, "ok", f"{out.splitlines()[0] if out else tool} ({exe})")
    except Exception as exc:
        add(tool, "warning", f"{exe} found but did not run: {exc}")
try:
    from corridorkey.runtime import RuntimePaths
    RuntimePaths.from_package(root).validate()
    add("weights", "ok", "Model weights and foundation models are present")
except Exception as exc:
    add("weights", "error", str(exc))
for key, path in (("disk_scratch", scratch), ("disk_output", outdir)):
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free / 2**30
        add(key, "ok" if free >= 20 else "warning", f"{free:.1f} GiB free for {path}")
    except Exception as exc:
        add(key, "warning", f"could not read free space for {path}: {exc}")
try:
    from ofx.protocol import default_socket
    sock = default_socket()
    add("ofx_socket", "ok" if sock.exists() else "warning",
        f"OFX engine socket {'present' if sock.exists() else 'not found (engine not running)'}: {sock}")
except Exception as exc:
    add("ofx_socket", "warning", f"OFX engine socket not checked: {exc}")
print("CK_CHECK_JSON " + json.dumps(items))
'''


@dataclass
class CheckItem:
    key: str
    status: str
    text: str


def parse_check_output(output: str) -> list[CheckItem]:
    """Items from the subprocess output; anything unusable becomes one error item."""
    for line in reversed(output.splitlines()):
        if line.startswith("CK_CHECK_JSON "):
            try:
                raw = json.loads(line[len("CK_CHECK_JSON "):])
                return [CheckItem(str(i.get("key", "")),
                                  i.get("status") if i.get("status") in MARKERS else WARN,
                                  str(i.get("text", ""))) for i in raw]
            except (ValueError, AttributeError, TypeError):
                break
    tail = "\n".join(output.strip().splitlines()[-8:])
    return [CheckItem("check", ERROR, "The system check did not produce a report."
                      + (f"\n{tail}" if tail else ""))]


def report_text(items: list[CheckItem]) -> str:
    return "\n".join(f"{MARKERS[i.status]}{i.text}" for i in items)


def report_json(items: list[CheckItem]) -> str:
    return json.dumps([i.__dict__ for i in items], indent=2)


def default_output_location() -> Path:
    return Path.home()


def write_support_zip(path: Path, items: list[CheckItem], app_data_dir: Path | None,
                      gui_log: str) -> list[str]:
    """Write the support zip; returns the member names. Never adds media files."""
    names = []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        def add(name: str, data: str | bytes) -> None:
            z.writestr(name, data)
            names.append(name)
        header = (f"CorridorKey support file, {datetime.now().isoformat(timespec='seconds')}\n"
                  f"{platform.platform()} / Python {sys.version.split()[0]}\n\n")
        add("system_check.txt", header + report_text(items) + "\n")
        add("system_check.json", report_json(items))
        add("gui_log.txt", gui_log)
        if app_data_dir is not None and app_data_dir.is_dir():
            # queue.json, queue.render.log, queue.render.json; small text files only.
            for source in sorted(app_data_dir.iterdir()):
                if (source.is_file() and source.suffix in (".json", ".log")
                        and source.stat().st_size <= 20 * 1024 * 1024):
                    add(f"app_data/{source.name}", source.read_bytes())
    return names


class SystemCheck(QObject):
    """Runs the check in a QProcess; emits finished_with(items)."""

    finished_with = Signal(object)

    def __init__(self, scratch: str, parent=None):
        super().__init__(parent)
        self._scratch = scratch
        self._proc: QProcess | None = None

    def start(self) -> None:
        proc = self._proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.setWorkingDirectory(str(ROOT))
        proc.finished.connect(self._done)
        proc.errorOccurred.connect(self._error)
        proc.start(python_exe(), ["-c", CHECK_SCRIPT, str(ROOT), self._scratch,
                                  str(default_output_location())])

    def _done(self, *_args) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        output = bytes(proc.readAllStandardOutput()).decode("utf-8", "replace")
        proc.deleteLater()
        self.finished_with.emit(parse_check_output(output))

    def _error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart and self._proc is not None:
            message = self._proc.errorString()
            self._proc.deleteLater()
            self._proc = None
            self.finished_with.emit([CheckItem("python", ERROR,
                                               f"Could not start {python_exe()}: {message}")])


class SystemCheckDialog(QDialog):
    def __init__(self, scratch: str, app_data_dir: Path | None, gui_log, parent=None):
        super().__init__(parent)
        self.setWindowTitle("System check")
        self.resize(720, 420)
        self._items: list[CheckItem] = []
        self._app_data_dir = app_data_dir
        self._gui_log = gui_log  # callable returning the log text
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(font(12, mono=True))
        self.text.setPlainText("Checking…")
        self.copy_button = QPushButton("Copy")
        self.copy_button.setEnabled(False)
        self.copy_button.clicked.connect(
            lambda: QApplication.clipboard().setText(report_text(self._items)))
        self.support_button = QPushButton("Create support file…")
        self.support_button.setEnabled(False)
        self.support_button.clicked.connect(self.create_support_file)
        self.note = QLabel("")
        self.note.setObjectName("subtle")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self.accept)
        buttons.addButton(self.copy_button, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(self.support_button, QDialogButtonBox.ButtonRole.ActionRole)
        column = QVBoxLayout(self)
        column.addWidget(self.text, 1)
        column.addWidget(self.note)
        column.addWidget(buttons)
        self.check = SystemCheck(scratch, self)
        self.check.finished_with.connect(self.set_items)
        self.check.start()

    def set_items(self, items: list[CheckItem]) -> None:
        self._items = items
        self.text.setPlainText(report_text(items))
        self.copy_button.setEnabled(True)
        self.support_button.setEnabled(True)

    def create_support_file(self) -> None:
        name = f"corridorkey-support-{datetime.now():%Y%m%d-%H%M%S}.zip"
        path, _ = QFileDialog.getSaveFileName(self, "Create support file", str(Path.home() / name),
                                              "Zip archive (*.zip)")
        if not path:
            return
        try:
            write_support_zip(Path(path), self._items, self._app_data_dir, self._gui_log())
        except OSError as exc:
            self.note.setText(f"Could not write the support file: {exc}")
            return
        self.note.setText(f"Saved {path}. It contains logs and paths but no media; "
                          "nothing was uploaded.")
