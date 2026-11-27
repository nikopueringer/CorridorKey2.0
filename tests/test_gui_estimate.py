"""Pre-render estimates, disk shortfall checks, OOM handling in the queue runner,
and the Resolve engine ready flag. No real processes are started."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QByteArray, QProcess
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

import gui.estimate as estimate
from gui.clips import DONE, FAILED, Clip
from gui.command import JobSettings
from gui.resolve_engine import ResolveEngine
from gui.runner import QueueRunner

GB = 1024 ** 3


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


# --- frames_to_render --------------------------------------------------------

def _clip(in_frame=None, out_frame=None):
    return Clip(Path("a.mov"), Path("a.mov"), False, in_frame=in_frame, out_frame=out_frame)


def test_frames_to_render_with_in_and_out():
    assert estimate.frames_to_render(_clip(10, 19), JobSettings(), 100) == 10


def test_frames_to_render_only_in_runs_to_end():
    assert estimate.frames_to_render(_clip(in_frame=40), JobSettings(), 100) == 60


def test_frames_to_render_only_out_starts_at_zero():
    assert estimate.frames_to_render(_clip(out_frame=9), JobSettings(), 100) == 10


def test_frames_to_render_out_beyond_total_is_clamped():
    assert estimate.frames_to_render(_clip(90, 500), JobSettings(), 100) == 10
    assert estimate.frames_to_render(_clip(out_frame=500), JobSettings(), 100) == 100


def test_frames_to_render_in_beyond_total_is_zero():
    assert estimate.frames_to_render(_clip(in_frame=200), JobSettings(), 100) == 0


def test_frames_to_render_quick_test_length_is_capped_by_total():
    assert estimate.frames_to_render(_clip(), JobSettings(num_frames=25), 100) == 25
    assert estimate.frames_to_render(_clip(), JobSettings(num_frames=250), 100) == 100


def test_frames_to_render_full_clip_without_quick_test():
    assert estimate.frames_to_render(_clip(), JobSettings(), 100) == 100


def test_frames_to_render_range_overrides_quick_test():
    assert estimate.frames_to_render(_clip(0, 4), JobSettings(num_frames=50), 100) == 5


def test_frames_to_render_unknown_total_is_none():
    assert estimate.frames_to_render(_clip(1, 5), JobSettings(num_frames=3), None) is None
    assert estimate.frames_to_render(_clip(), JobSettings(), None) is None


# --- disk_shortfalls ---------------------------------------------------------

def _two_volumes(monkeypatch, tmp_path, free_by_volume):
    """Put vol_a and vol_b on different fake devices with fixed free space."""
    vol_a, vol_b = tmp_path / "vol_a", tmp_path / "vol_b"
    vol_a.mkdir()
    vol_b.mkdir()

    def fake_stat(path):
        return SimpleNamespace(st_dev=2 if str(path).startswith(str(vol_b)) else 1)

    def fake_free(path):
        return free_by_volume[2 if str(path).startswith(str(vol_b)) else 1]

    monkeypatch.setattr(estimate, "os", SimpleNamespace(stat=fake_stat, environ=os.environ))
    monkeypatch.setattr(estimate, "free_bytes", fake_free)
    return vol_a, vol_b


def test_disk_shortfalls_reports_only_the_short_volume(monkeypatch, tmp_path):
    vol_a, vol_b = _two_volumes(monkeypatch, tmp_path, {1: 1 * GB, 2: 500 * GB})

    short = estimate.disk_shortfalls([(vol_a / "out1", 2 * GB), (vol_b / "out2", 2 * GB)])

    assert len(short) == 1
    probe, needed, free = short[0]
    assert probe == vol_a
    assert needed == 2 * GB
    assert free == 1 * GB


def test_disk_shortfalls_sums_destinations_on_the_same_volume(monkeypatch, tmp_path):
    vol_a, vol_b = _two_volumes(monkeypatch, tmp_path, {1: 3 * GB, 2: 500 * GB})

    short = estimate.disk_shortfalls([(vol_a / "x", 2 * GB), (vol_a / "y", 2 * GB),
                                      (vol_b / "z", 2 * GB)])

    assert [(probe, needed) for probe, needed, _ in short] == [(vol_a, 4 * GB)]


def test_disk_shortfalls_nonexistent_destination_uses_nearest_parent(monkeypatch, tmp_path):
    vol_a, vol_b = _two_volumes(monkeypatch, tmp_path, {1: 1 * GB, 2: 500 * GB})
    missing = vol_a / "not" / "yet" / "created" / "out"
    assert not missing.exists()

    short = estimate.disk_shortfalls([(missing, 2 * GB)])

    assert [probe for probe, _, _ in short] == [vol_a]


def test_disk_shortfalls_empty_when_space_is_enough(monkeypatch, tmp_path):
    vol_a, _ = _two_volumes(monkeypatch, tmp_path, {1: 500 * GB, 2: 500 * GB})
    assert estimate.disk_shortfalls([(vol_a / "out", 2 * GB)]) == []


# --- summary_text ------------------------------------------------------------

def _estimate_dict(disk_bytes):
    return {"vram_gb": 6.25, "disk_bytes": disk_bytes, "frames": 120, "window": 24}


def test_summary_text_without_estimate_says_unavailable():
    text = estimate.summary_text(None, None, True)
    assert text == "Estimate unavailable until the clip can be probed."


def test_summary_text_warns_when_disk_is_short(monkeypatch, tmp_path):
    monkeypatch.setattr(estimate, "free_bytes", lambda path: 1 * GB)

    text = estimate.summary_text(_estimate_dict(5 * GB), tmp_path, auto_vram=True)

    assert "GB GPU memory" in text
    assert "Auto window" in text
    assert "120 frames" in text
    assert "not enough disk space" in text


def test_summary_text_no_warning_when_disk_is_enough(monkeypatch, tmp_path):
    monkeypatch.setattr(estimate, "free_bytes", lambda path: 50 * GB)

    text = estimate.summary_text(_estimate_dict(5 * GB), tmp_path, auto_vram=False)

    assert "window 24" in text
    assert "not enough disk space" not in text


def test_summary_text_without_destination_omits_free_space(monkeypatch):
    monkeypatch.setattr(estimate, "free_bytes", lambda path: pytest.fail("should not probe"))
    text = estimate.summary_text(_estimate_dict(5 * GB), None, auto_vram=True)
    assert "free" not in text
    assert "not enough disk space" not in text


# --- clip_estimate on a frame folder ----------------------------------------

def test_clip_estimate_for_png_frame_folder(app, tmp_path):
    estimate._frames_dims.cache_clear()
    folder = tmp_path / "frames"
    folder.mkdir()
    for index in range(3):
        image = QImage(64, 48, QImage.Format.Format_RGB32)
        image.fill(0xFF336699)
        assert image.save(str(folder / f"frame_{index:04d}.png"), "PNG")

    clip = Clip(folder, folder, True)
    result = estimate.clip_estimate(clip, JobSettings())

    assert result is not None
    assert result["frames"] == 3
    assert result["vram_gb"] > 0
    assert result["disk_bytes"] > 0
    estimate._frames_dims.cache_clear()


# --- QueueRunner OOM handling (fake process, no real subprocess) ------------

class FakeProc:
    """Stands in for QProcess: no output left to read, nothing to delete."""

    def readAllStandardOutput(self):
        return QByteArray(b"")

    def deleteLater(self):
        pass


OOM_LINE = ("[AUTO VRAM] CUDA out of memory at hann_chunk=48, low_vram=False; "
            "retrying with a smaller profile (attempt 1/3).")


def _runner_with_running_clip(tmp_path, monkeypatch):
    runner = QueueRunner()
    clip = Clip(tmp_path / "clip.mov", tmp_path / "clip.mov", False)
    runner._clip = clip
    runner._proc = FakeProc()
    runner._clip_started_at = 0.0
    calls = []
    monkeypatch.setattr(runner, "_start_next", lambda: calls.append("start_next"))
    finished = []
    runner.finished.connect(lambda: finished.append(True))
    return runner, clip, calls, finished


def test_auto_vram_retry_line_does_not_pause_queue(app, tmp_path, monkeypatch):
    runner, clip, calls, finished = _runner_with_running_clip(tmp_path, monkeypatch)

    runner._handle(OOM_LINE)
    assert runner._out_of_memory is True
    assert "retrying" in clip.detail.lower()
    runner._on_finished(0, QProcess.ExitStatus.NormalExit)

    assert clip.status == DONE
    assert calls == ["start_next"]
    assert finished == []


def test_genuine_failure_after_oom_line_pauses_queue(app, tmp_path, monkeypatch):
    runner, clip, calls, finished = _runner_with_running_clip(tmp_path, monkeypatch)

    runner._handle(OOM_LINE)
    runner._on_finished(1, QProcess.ExitStatus.NormalExit)

    assert clip.status == FAILED
    assert "GPU memory exhausted" in clip.detail
    assert calls == []
    assert finished == [True]


# --- ResolveEngine ready flag -----------------------------------------------

class FakeEngineProc:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def readAllStandardOutput(self):
        return self._chunks.pop(0) if self._chunks else b""

    def deleteLater(self):
        pass


def test_resolve_engine_ready_flag_follows_output_and_exit(app):
    engine = ResolveEngine()
    changed = []
    engine.changed.connect(changed.append)
    assert engine.ready is False

    engine.proc = FakeEngineProc([b"loading weights\nCK_ENGINE_READY /tmp/x\n"])
    engine._read()
    assert engine.ready is True
    assert changed[-1] == "Resolve engine ready"

    engine.proc = FakeEngineProc([])
    engine._finished(0, QProcess.ExitStatus.NormalExit)
    assert engine.ready is False
    assert engine.proc is None
    assert changed[-1] == "Resolve engine stopped"
