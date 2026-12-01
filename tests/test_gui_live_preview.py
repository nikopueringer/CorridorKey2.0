from __future__ import annotations

import os
import socket
import struct
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from gui.clips import Clip
from gui.live_preview import LivePreviewClient, qimage_to_float_rgba
from gui.viewer import ViewerPanel
from ofx import protocol


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FakeEngine:
    """Unix-socket server speaking protocol v2; behaviour set per test."""

    def __init__(self, monkeypatch, mode="ok"):
        self.dir = tempfile.mkdtemp(prefix="ck")
        self.path = Path(self.dir) / "e.sock"
        monkeypatch.setattr(protocol, "default_socket", lambda: self.path)
        self.mode = mode
        self.headers = []
        self.dropped = []
        self.release = threading.Event()
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.path))
        self.server.listen(4)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            header = protocol.read_request_header(conn)
            request = protocol.parse_request(header)
            self.headers.append(struct.unpack("<8sIIIIfIfII", header))
            data = protocol.receive(conn, request.payload_bytes)
            if self.mode == "hold":
                self.release.wait(5)
                if protocol.disconnected(conn):
                    self.dropped.append(request.width)
                    return
            if self.mode == "error":
                protocol.send_error(conn, RuntimeError("model exploded"))
                return
            px = np.frombuffer(data, dtype="<f4").reshape(request.height, request.width, 4).copy()
            px[:, :, 3] = 0.5
            conn.sendall(protocol.RESPONSE.pack(protocol.RESPONSE_MAGIC, 0, px.nbytes) + px.tobytes())
        except Exception:
            pass
        finally:
            conn.close()

    def close(self):
        self.server.close()


def wait_for(app, cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def frame(w, h, value=0.25):
    out = np.full((h, w, 4), value, np.float32)
    out[:, :, 3] = 1.0
    return out


def test_client_sends_v2_header_and_receives(app, monkeypatch):
    engine = FakeEngine(monkeypatch)
    client = LivePreviewClient()
    got, errors = [], []
    client.finished.connect(got.append)
    client.failed.connect(errors.append)
    client.request(frame(6, 4), linear=False, despill=0.7, despill_color="blue",
                   despill_method="max", model_scale=0.5, low_memory=True)
    assert wait_for(app, lambda: got or errors)
    assert not errors and got[0].shape == (4, 6, 4) and np.allclose(got[0][:, :, 3], 0.5)
    magic, w, h, ch, flags, despill, size, scale, color, method = engine.headers[0]
    assert (magic, w, h, ch, size) == (b"CK2REQ02", 6, 4, 4, 6 * 4 * 16)
    assert flags == protocol.LOW_MEMORY and abs(despill - 0.7) < 1e-6
    assert (scale, color, method) == (0.5, 2, 1)
    client.shutdown()
    engine.close()


def test_client_linear_flag(app, monkeypatch):
    engine = FakeEngine(monkeypatch)
    client = LivePreviewClient()
    got = []
    client.finished.connect(got.append)
    client.request(frame(2, 2), linear=True)
    assert wait_for(app, lambda: got)
    assert engine.headers[0][4] == protocol.LINEAR
    client.shutdown()
    engine.close()


def test_error_propagates(app, monkeypatch):
    engine = FakeEngine(monkeypatch, "error")
    client = LivePreviewClient()
    errors = []
    client.failed.connect(errors.append)
    client.request(frame(2, 2))
    assert wait_for(app, lambda: errors)
    assert "model exploded" in errors[0]
    client.shutdown()
    engine.close()


def test_connection_refused_is_reported(app, monkeypatch):
    monkeypatch.setattr(protocol, "default_socket", lambda: Path(tempfile.mkdtemp()) / "none.sock")
    client = LivePreviewClient()
    errors = []
    client.failed.connect(errors.append)
    client.request(frame(2, 2))
    assert wait_for(app, lambda: errors)
    assert "OFX engine" in errors[0]
    client.shutdown()


def test_newer_request_cancels_older(app, monkeypatch):
    engine = FakeEngine(monkeypatch, "hold")
    client = LivePreviewClient()
    got = []
    client.finished.connect(got.append)
    client.request(frame(2, 2))
    assert wait_for(app, lambda: engine.headers)
    client.request(frame(4, 4))
    assert wait_for(app, lambda: len(engine.headers) == 2)
    engine.release.set()
    assert wait_for(app, lambda: got)
    app.processEvents()
    time.sleep(0.1)
    app.processEvents()
    assert len(got) == 1 and got[0].shape == (4, 4, 4)   # only the newest delivered
    assert 2 in engine.dropped                            # worker saw the closed socket
    client.shutdown()
    engine.close()


def test_cancel_drops_result(app, monkeypatch):
    engine = FakeEngine(monkeypatch, "hold")
    client = LivePreviewClient()
    got, errors = [], []
    client.finished.connect(got.append)
    client.failed.connect(errors.append)
    client.request(frame(2, 2))
    assert wait_for(app, lambda: engine.headers)
    client.cancel()
    engine.release.set()
    wait_for(app, lambda: False, 0.4)
    assert not got and not errors
    client.shutdown()
    engine.close()


def test_qimage_roundtrip():
    img = QImage(5, 3, QImage.Format.Format_RGB888)
    img.fill(0xFF8040)
    arr = qimage_to_float_rgba(img)
    assert arr.shape == (3, 5, 4) and arr.dtype == np.float32
    assert np.allclose(arr[0, 0], [1.0, 128 / 255, 64 / 255, 1.0], atol=1e-3)


class FakeLoader(QObject):
    loaded = Signal(str, int, int, float, QImage)
    failed = Signal(str, str)
    count_corrected = Signal(str, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.requests = []

    def request(self, path, index, **kwargs):
        self.requests.append((str(path), index, kwargs))

    def shutdown(self):
        pass


def make_viewer(tmp_path, ready=True):
    loader = FakeLoader()
    viewer = ViewerPanel(loader)
    clip = Clip(tmp_path / "a.mov", tmp_path / "a.mov", False)
    viewer.set_clip(clip, {})
    img = QImage(8, 6, QImage.Format.Format_RGB888)
    img.fill(0x204060)
    loader.loaded.emit(str(clip.source), 0, 10, 24.0, img)
    state = {"ready": ready, "starts": 0,
             "params": dict(despill=0.5, despill_color="auto", despill_method="average",
                            model_scale=1.0, low_memory=False)}

    def start():
        state["starts"] += 1

    viewer.set_live_preview(lambda: state["params"], lambda: state["ready"], start)
    return viewer, loader, clip, state


def test_viewer_requests_engine_once_when_not_ready(app, tmp_path):
    viewer, loader, clip, state = make_viewer(tmp_path, ready=False)
    viewer.preview_key()
    viewer.preview_key()
    assert state["starts"] == 1
    assert viewer.live_label.text() == "Start the OFX engine to preview"
    assert not viewer.has_view("live")


def test_viewer_live_tab_appears_and_invalidates(app, monkeypatch, tmp_path):
    engine = FakeEngine(monkeypatch)
    viewer, loader, clip, state = make_viewer(tmp_path)
    viewer.preview_key()
    assert wait_for(app, lambda: viewer.has_view("live"))
    assert viewer._view == "live" and viewer.image.has_image()
    assert engine.headers[0][1:4] == (8, 6, 4) and engine.headers[0][4] == 0   # sRGB, not linear
    assert viewer.live_label.text().startswith("Live key")
    live_button = next(b for b in viewer.tabs.buttons() if b.property("view") == "live")
    assert live_button.isEnabled() and live_button.isChecked()
    # compare modes can pick it
    viewer.set_mode("wipe")
    assert viewer.compare_combo.findData("live") >= 0
    viewer.set_compare_view("live")
    assert viewer.image.has_compare()
    viewer.set_mode("single")
    # params change invalidates
    state["params"] = dict(state["params"], despill=0.9)
    viewer._live_tick()
    assert not viewer.has_view("live") and viewer._view == "input"
    viewer.shutdown()
    engine.close()


def test_frame_change_cancels_pending_and_invalidates(app, monkeypatch, tmp_path):
    engine = FakeEngine(monkeypatch, "hold")
    viewer, loader, clip, state = make_viewer(tmp_path)
    viewer.preview_key()
    assert wait_for(app, lambda: engine.headers)
    viewer.step(1)                     # frame change while pending
    engine.release.set()
    wait_for(app, lambda: False, 0.4)
    assert not viewer.has_view("live")
    assert viewer.live_button.isEnabled()
    viewer.shutdown()
    engine.close()


def test_viewer_shows_inline_error(app, monkeypatch, tmp_path):
    engine = FakeEngine(monkeypatch, "error")
    viewer, loader, clip, state = make_viewer(tmp_path)
    viewer.preview_key()
    assert wait_for(app, lambda: "model exploded" in viewer.live_label.text())
    assert not viewer.has_view("live") and viewer.live_button.isEnabled()
    viewer.shutdown()
    engine.close()


def test_live_decode_ignores_previous_clip_at_same_frame(app, monkeypatch, tmp_path):
    viewer, loader, clip, state = make_viewer(tmp_path)
    sent = []
    monkeypatch.setattr(viewer, "_live_send", sent.append)
    viewer._input_image = None
    viewer.preview_key()
    viewer._on_live_input(str(tmp_path / "previous.mov"), 0, 10, 24.0, QImage(8, 6, QImage.Format.Format_RGB888))
    assert sent == []
    assert viewer._live_fetching == 0
    viewer._on_live_input_failed(str(tmp_path / "previous.mov"), "old decode failed")
    assert viewer._live_pending is not None
    viewer._on_live_input(str(clip.source), 0, 10, 24.0, QImage(8, 6, QImage.Format.Format_RGB888))
    assert len(sent) == 1
    viewer.shutdown()
