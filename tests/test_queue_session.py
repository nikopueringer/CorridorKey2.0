import json
from pathlib import Path

import pytest

from gui.clips import Clip, DONE, FAILED, HINT_VIDEO, QUEUED, RUNNING, STOPPED
from gui.command import JobSettings
from gui.session import (
    QueueSession,
    SessionLoadError,
    SessionLockedError,
    SessionSaveError,
    SessionState,
)


def _clip(root: Path, status=QUEUED, **overrides) -> Clip:
    values = dict(
        path=root / "chosen.mov",
        source=root / "source.mov",
        is_frames=False,
        hint_kind=HINT_VIDEO,
        hint_path=root / "hint.mov",
        input_color_space="sony_slog3_sgamut3_cine",
        status=status,
        progress=0.63,
        detail="last message",
        timing_summary="Key 0:40 · Total 1:00",
        output_dir=root / "out_chosen",
    )
    values.update(overrides)
    return Clip(**values)


def test_round_trip_all_clip_settings_and_missing_sources(tmp_path):
    missing = tmp_path / "removed-after-queue.mov"
    state = SessionState(
        clips=[_clip(tmp_path, source=missing)],
        settings=JobSettings(
            outputs=["alpha", "cutout"],
            output_format="exr",
            preview_format="match",
            exr_dtype="float",
            cutout_linear=True,
            color_output="source_rgb",
            input_range="full",
            display_mapping="opendrt_base",
            mapping_output="sdr",
            despill_strength=0.25,
            hint_quality=0.6,
            carry_hint=False,
            carry_hint_quality=0.8,
            frame_colour="linear",
            frame_dir_fps=50.0,
            auto_vram=False,
            low_vram=True,
            hann_chunk=32,
            hann_stride=16,
            temp_dir="/tmp/ck-temp",
            num_frames=90,
            start_mode="middle",
            output_parent=str(tmp_path / "outputs"),
        ),
        selected_sources=[str(missing)],
        active_job={"token": "attempt-123", "source": str(missing), "output_dir": str(tmp_path / "out")},
    )
    path = tmp_path / "session" / "queue.json"

    with QueueSession(path) as session:
        session.save(state)
        restored = session.load()

    clip = restored.clips[0]
    original = state.clips[0]
    for name in (
        "path", "source", "is_frames", "hint_kind", "hint_path", "input_color_space",
        "status", "progress", "detail", "timing_summary", "output_dir",
    ):
        assert getattr(clip, name) == getattr(original, name)
    assert not missing.exists()  # missing media remains queued for remounting
    assert restored.settings.to_dict() == state.settings.to_dict()
    assert restored.selected_sources == [str(missing)]
    assert restored.active_job == state.active_job


@pytest.mark.parametrize(
    ("source_status", "expected_status", "expected_detail"),
    [
        (RUNNING, QUEUED, "Interrupted while running; rerun starts from the first frame."),
        (STOPPED, QUEUED, "Stopped before completion; select Run queue to restart from the first frame."),
        (DONE, DONE, "last message"),
        (FAILED, FAILED, "last message"),
        (QUEUED, QUEUED, "last message"),
    ],
)
def test_load_normalizes_only_interrupted_statuses(tmp_path, source_status, expected_status, expected_detail):
    clip = _clip(tmp_path, status=source_status)
    path = tmp_path / "queue.json"
    with QueueSession(path) as session:
        session.save(SessionState(clips=[clip]))
        raw = json.loads(path.read_text())
        assert raw["clips"][0]["status"] == source_status
        restored = session.load().clips[0]
    assert restored.status == expected_status
    assert restored.detail == expected_detail
    if source_status in {RUNNING, STOPPED}:
        assert restored.progress == 0.0
        assert restored.timing_summary == ""
    else:
        assert restored.progress == clip.progress
        assert restored.timing_summary == clip.timing_summary


def test_bad_json_and_unknown_version_are_preserved_and_cannot_be_overwritten(tmp_path):
    path = tmp_path / "queue.json"
    for contents in (b'{"unfinished":', b'{"version": 999, "clips": []}'):
        path.write_bytes(contents)
        with QueueSession(path) as session:
            with pytest.raises(SessionLoadError):
                session.load()
            with pytest.raises(SessionSaveError):
                session.save(SessionState(clips=[_clip(tmp_path)]))
        assert path.read_bytes() == contents


def test_lock_is_exclusive_for_the_session_lifetime(tmp_path):
    path = tmp_path / "queue.json"
    first = QueueSession(path)
    second = QueueSession(path)
    first.acquire_lock()
    try:
        with pytest.raises(SessionLockedError):
            second.acquire_lock()
    finally:
        first.close()
    second.acquire_lock()
    second.close()


def test_failed_atomic_replace_keeps_previous_snapshot_intact(tmp_path, monkeypatch):
    import gui.session as session_module

    path = tmp_path / "queue.json"
    with QueueSession(path) as session:
        session.save(SessionState(clips=[_clip(tmp_path)]))
        original = path.read_bytes()

        def fail_replace(_source, _destination):
            raise OSError("simulated replace failure")

        monkeypatch.setattr(session_module.os, "replace", fail_replace)
        with pytest.raises(SessionSaveError, match="simulated replace failure"):
            session.save(SessionState(clips=[_clip(tmp_path, detail="new state")]))

    assert path.read_bytes() == original
    assert list(tmp_path.glob(".queue.json.*.tmp")) == []


def test_non_finite_progress_is_rejected_before_write(tmp_path):
    path = tmp_path / "queue.json"
    with QueueSession(path) as session:
        with pytest.raises(ValueError, match="finite"):
            session.save(SessionState(clips=[_clip(tmp_path, progress=float("nan"))]))
    assert not path.exists()


@pytest.mark.parametrize("corruption", ["setting_type", "duplicate_source", "missing_token"])
def test_malformed_session_rejected_before_widget_restore(tmp_path, corruption):
    path = tmp_path / "queue.json"
    with QueueSession(path) as session:
        session.save(SessionState(clips=[_clip(tmp_path)]))
        payload = json.loads(path.read_text())
        if corruption == "setting_type":
            payload["settings"]["hann_chunk"] = "bad"
        elif corruption == "duplicate_source":
            payload["clips"].append(payload["clips"][0])
        else:
            payload["active_job"] = {"source": "s.mov", "output_dir": "out"}
        path.write_text(json.dumps(payload))
        original = path.read_bytes()
        with pytest.raises(SessionLoadError):
            session.load()
        with pytest.raises(SessionSaveError):
            session.save(SessionState())
        assert path.read_bytes() == original
