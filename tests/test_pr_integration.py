"""Tests for the upstream-PR integration: estimates, OOM retry, region-index
cache, MoGe trim, parallel EXR writes and resident-weights phase setup."""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torch import nn

import corridorkey.runtime as runtime
from corridorkey import blocks, estimates, video_io
from corridorkey.foundations import drop_unused_foundation_parts
from corridorkey.outputs import GENERATIONS_DIR
from corridorkey.video_io import ExrSequenceWriter, WriterConfig

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# 1. estimates
# --------------------------------------------------------------------------

def test_estimates_imports_without_torch():
    code = ("import sys; import corridorkey.estimates as e; "
            "assert 'torch' not in sys.modules, 'torch was imported'; "
            "e.estimate_render_requirements(1080, 1920, 10)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_runtime_reexports_estimate_names():
    for name in ("_VRAM_PEAK_GB", "_VRAM_MARGIN_SCALE", "_VRAM_MARGIN_GB", "_interp",
                 "estimate_peak_vram_gb", "select_vram_profile",
                 "estimate_render_requirements"):
        assert getattr(runtime, name) is getattr(estimates, name)


def test_select_vram_profile_ceiling_skips_large_profiles():
    shape = (1080, 1920)
    base = estimates.select_vram_profile(shape, 200, 1000.0)
    assert base[0] == 80 and base[3] > 0
    chunk, _, low, est = estimates.select_vram_profile(shape, 200, 1000.0, ceiling_gb=base[3])
    assert est < base[3] and (chunk, low) != (base[0], base[2])
    # Nothing under the ceiling: single-frame low-VRAM fallback.
    assert estimates.select_vram_profile(shape, 200, 1000.0, ceiling_gb=0.0)[:3] == (1, 1, True)


# --------------------------------------------------------------------------
# 2. OOM retry
# --------------------------------------------------------------------------

def _oom_cuda():
    return torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 GiB")


def _oom_mps():
    return RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)")


def test_oom_detection():
    assert runtime.is_out_of_memory(_oom_cuda()) == (True, "CUDA")
    assert runtime.is_out_of_memory(_oom_mps()) == (True, "MPS")
    assert runtime.is_out_of_memory(RuntimeError("something else"))[0] is False
    assert runtime.is_out_of_memory(ValueError("MPS backend out of memory"))[0] is False


def _retry_harness(monkeypatch, tmp_path, errors, **cfg_kwargs):
    """Drive run_inference's retry loop with a fake single attempt."""
    monkeypatch.setattr(runtime, "validate_destination", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "empty_cache", lambda *_: None)
    monkeypatch.setattr(runtime, "model_device", lambda _m: torch.device("cpu"))
    seen = []
    pending = list(errors)

    def once(model, src, out, cfg, writer_cfg, **kw):
        # What _run_inference_once's apply_auto_vram does, against fixed memory.
        chunk, stride, low, est = estimates.select_vram_profile(
            (1080, 1920), 200, 24.0, ceiling_gb=cfg.vram_ceiling_gb)
        cfg.hann_chunk, cfg.hann_stride, cfg.low_vram = chunk, stride, low
        cfg.vram_estimate_gb = est
        seen.append((chunk, low, est, id(cfg)))
        if pending:
            raise pending.pop(0)
        return "ok"

    monkeypatch.setattr(runtime, "_run_inference_once", once)
    cfg = runtime.InferenceConfig(temp_dir=tmp_path, **cfg_kwargs)
    return cfg, seen


def _call(cfg):
    return runtime.run_inference(object(), "in", "out", cfg, WriterConfig(),
                                 initial_hint_path=None, hint_video_path=None)


def test_oom_retry_shrinks_profile_and_terminates(monkeypatch, tmp_path, capsys):
    cfg, seen = _retry_harness(monkeypatch, tmp_path, [_oom_cuda(), _oom_cuda()],
                               auto_vram=True)
    assert _call(cfg) == "ok"
    assert len(seen) == 3
    estimates_seen = [s[2] for s in seen]
    assert estimates_seen[0] > estimates_seen[1] > estimates_seen[2]
    assert len({s[3] for s in seen}) == 1  # same cfg object every attempt
    out = capsys.readouterr().out
    assert "[AUTO VRAM] CUDA out of memory" in out and "hann_chunk=" in out


def test_oom_retry_recognises_mps(monkeypatch, tmp_path, capsys):
    cfg, seen = _retry_harness(monkeypatch, tmp_path, [_oom_mps()], auto_vram=True)
    assert _call(cfg) == "ok" and len(seen) == 2
    out = capsys.readouterr().out
    assert "out of memory" in out and "MPS" in out


def test_oom_retry_is_bounded(monkeypatch, tmp_path):
    cfg, seen = _retry_harness(monkeypatch, tmp_path, [_oom_cuda()] * 20, auto_vram=True)
    with pytest.raises(torch.OutOfMemoryError):
        _call(cfg)
    assert len(seen) == runtime.MAX_OOM_RETRIES + 1


def test_oom_without_auto_vram_reraises(monkeypatch, tmp_path):
    cfg, seen = _retry_harness(monkeypatch, tmp_path, [_oom_cuda()], auto_vram=False)
    cfg.vram_estimate_gb = 5.0
    with pytest.raises(torch.OutOfMemoryError):
        _call(cfg)
    assert len(seen) == 1


def test_oom_at_smallest_profile_reraises(monkeypatch, tmp_path):
    cfg, seen = _retry_harness(monkeypatch, tmp_path, [_oom_mps()] * 5, auto_vram=True,
                               hann_chunk=1, hann_stride=1, low_vram=True)
    # Force the harness to keep the smallest profile.
    monkeypatch.setattr(estimates, "select_vram_profile",
                        lambda *a, **k: (1, 1, True, 1.0))
    with pytest.raises(RuntimeError, match="out of memory"):
        _call(cfg)
    assert len(seen) == 1


def test_oom_uses_profile_selected_during_attempt(monkeypatch, tmp_path, capsys):
    # Automatic sizing may replace the caller's single-frame starting profile.
    cfg, seen = _retry_harness(monkeypatch, tmp_path, [_oom_cuda()], auto_vram=True,
                               hann_chunk=1, hann_stride=1, low_vram=True)
    assert _call(cfg) == "ok"
    assert len(seen) == 2
    assert f"hann_chunk={seen[0][0]}, low_vram={seen[0][1]}" in capsys.readouterr().out


def test_oom_stops_when_auto_sizing_reaches_smallest_profile(monkeypatch, tmp_path):
    cfg, seen = _retry_harness(monkeypatch, tmp_path, [_oom_cuda()] * 5, auto_vram=True)
    monkeypatch.setattr(estimates, "select_vram_profile",
                        lambda *a, **k: (1, 1, True, 1.0))
    with pytest.raises(torch.OutOfMemoryError):
        _call(cfg)
    assert len(seen) == 1


def test_non_oom_errors_are_not_retried(monkeypatch, tmp_path):
    cfg, seen = _retry_harness(monkeypatch, tmp_path, [RuntimeError("boom")], auto_vram=True)
    with pytest.raises(RuntimeError, match="boom"):
        _call(cfg)
    assert len(seen) == 1


def test_source_rgb_cfg_copy_is_the_object_the_loop_reads(monkeypatch, tmp_path):
    cfg, seen = _retry_harness(monkeypatch, tmp_path, [_oom_cuda()], auto_vram=True,
                               color_output="source_rgb", exr_dtype="half")
    assert _call(cfg) == "ok"
    assert len(seen) == 2 and seen[0][3] == seen[1][3]
    assert seen[1][2] < seen[0][2]  # the copy's ceiling took effect: no endless loop


# Real pipeline: an OOM mid stage 1 / mid stage 2 must not leave partial output.

from test_runtime_publication import (  # noqa: E402
    _Model, _config, _fake_hann, _fake_render, _make_source, _run,
)


@pytest.mark.parametrize("where", ["stage1", "stage2"])
def test_retry_after_mid_stage_oom_publishes_one_clean_generation(
        monkeypatch, tmp_path, where, capsys):
    monkeypatch.setattr(runtime, "memory_budget_gb", lambda _d: 1000.0)
    ladder = [(8, 10.0), (4, 5.0), (2, 2.0), (1, 1.0)]

    def profile(_shape, _frames, _budget, ceiling_gb=None):
        for chunk, est in ladder:
            if ceiling_gb is None or est < ceiling_gb:
                return chunk, max(1, chunk // 2), False, est
        return 1, 1, True, 1.0

    monkeypatch.setattr(runtime, "select_vram_profile", profile)
    calls = {"hann": 0, "render": 0, "chunks": []}

    def hann(model, source, meta, **kw):
        calls["hann"] += 1
        calls["chunks"].append(kw["chunk"])
        if where == "stage1" and calls["hann"] == 1:
            raise _oom_cuda()
        return _fake_hann(model, source, meta, **kw)

    def render(meta, outputs, checker, logits):
        calls["render"] += 1
        if where == "stage2" and calls["render"] == 2:
            raise _oom_mps()
        return _fake_render(meta, outputs, checker, logits)

    monkeypatch.setattr(runtime, "hann_stage1_stream", hann)
    monkeypatch.setattr(runtime, "_render_predictions_exr_torch", render)
    source = _make_source(tmp_path / "source", count=3)
    output = tmp_path / "output"
    cfg = _config(tmp_path)
    cfg.auto_vram = True
    cfg.outputs = {"alpha", "fg"}
    snapshot = _run(_Model(), source, output, cfg)

    assert len(calls["chunks"]) >= 2
    assert calls["chunks"][1] < calls["chunks"][0]
    assert "out of memory" in capsys.readouterr().out
    for directory in snapshot.values():
        assert len(sorted(directory.glob("*.exr"))) == 3
    generations = [p for p in (output / GENERATIONS_DIR).iterdir()] \
        if (output / GENERATIONS_DIR).exists() else []
    assert len(generations) <= 1
    leftovers = [p for p in output.rglob("*") if "stage" in p.name.lower()
                 or p.name.endswith(".tmp")]
    assert leftovers == []


# --------------------------------------------------------------------------
# 7. resident weights in normal mode
# --------------------------------------------------------------------------

class _CountingModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))
        self.moves = 0

    def to(self, *a, **k):
        self.moves += 1
        return super().to(*a, **k)

    def cpu(self):
        self.moves += 1
        return super().cpu()


class _Stage2Counting(_CountingModule):
    def forward(self, rgb, _baton):
        b, t, _, h, w = rgb.shape
        return torch.zeros((b, t, 4, h, w)) + self.p


def test_normal_mode_does_not_move_weights_between_runs(monkeypatch, tmp_path):
    flushes = []
    monkeypatch.setattr(runtime, "empty_cache", lambda d: flushes.append(d))
    monkeypatch.setattr(runtime, "hann_stage1_stream", _fake_hann)
    monkeypatch.setattr(runtime, "_render_predictions_exr_torch", _fake_render)
    model = _Model()
    model.foundations = _CountingModule()
    model.foundations.rvm = None
    model.stage1 = _CountingModule()
    model.stage2 = _Stage2Counting()
    source = _make_source(tmp_path / "source")
    for run in range(2):
        _run(model, source, tmp_path / f"out{run}", _config(tmp_path))
    for part in (model.foundations, model.stage1, model.stage2):
        assert part.moves == 0
    assert flushes.count(torch.device("cpu")) <= 2  # only the end-of-run flushes


def test_normal_phase_setup_places_everything_on_device_and_low_vram_unchanged(monkeypatch):
    monkeypatch.setattr(runtime, "empty_cache", lambda *_: None)

    class M:
        def __init__(self, dev):
            self.device = torch.device(dev)
            self.moves = 0

        def parameters(self):
            return iter([SimpleNamespace(device=self.device)])

        def to(self, target):
            self.moves += 1
            self.device = torch.device(target)

        def cpu(self):
            self.to("cpu")

    model = SimpleNamespace(_runtime_device=torch.device("mps"),
                            foundations=M("cpu"), stage1=M("mps"), stage2=M("cpu"))
    runtime._phase1_setup(model)
    assert all(m.device.type == "mps" for m in (model.foundations, model.stage1, model.stage2))
    assert model.stage1.moves == 0  # already resident
    before = (model.foundations.moves, model.stage1.moves, model.stage2.moves)
    runtime._phase1_setup(model)
    assert before == (model.foundations.moves, model.stage1.moves, model.stage2.moves)
    runtime._phase1_setup(model, stage1_on_gpu=False)
    assert (model.foundations.device.type, model.stage1.device.type,
            model.stage2.device.type) == ("mps", "cpu", "cpu")


# --------------------------------------------------------------------------
# 4. region-index cache
# --------------------------------------------------------------------------

@pytest.fixture
def region_cache_restore():
    yield
    blocks.set_region_index_cache(True, max_entries=64)


def _region_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    shape = (8, 2, 6, 4)  # batch_windows=2 * num_windows=4, heads, tokens, dim
    return [torch.randn(shape, generator=g) for _ in range(3)]


GROUPS = (4, (0,), (((0, 1, 2), (1, 2)), ((3, 4, 5), (3,))))


def test_region_cache_is_bit_identical(region_cache_restore):
    q, k, v = _region_inputs()
    blocks.set_region_index_cache(False)
    ref = blocks._sdpa_with_region_groups(q, k, v, *GROUPS)
    blocks.set_region_index_cache(True)
    first = blocks._sdpa_with_region_groups(q, k, v, *GROUPS)
    second = blocks._sdpa_with_region_groups(q, k, v, *GROUPS)  # served from cache
    assert torch.equal(ref, first) and torch.equal(ref, second)
    assert len(blocks._REGION_INDEX_CACHE) > 0


def test_region_cache_is_bounded(region_cache_restore):
    blocks.set_region_index_cache(True, max_entries=5)
    q, k, v = _region_inputs()
    for n in range(40):
        groups = (4, (0,), (((0, 1, 2), (1, 2)), ((3, 4, 5), (3,)), ((n % 6,), (2,))))
        blocks._sdpa_with_region_groups(q, k, v, *groups)
        assert len(blocks._REGION_INDEX_CACHE) <= 5
    blocks.set_region_index_cache(False)
    assert blocks._REGION_INDEX_CACHE is None


# --------------------------------------------------------------------------
# 5. MoGe trim
# --------------------------------------------------------------------------

def test_drop_unused_foundation_parts(monkeypatch):
    flushed = []
    import corridorkey.device as dev
    monkeypatch.setattr(dev, "empty_cache", lambda d: flushed.append(d))
    moge = nn.Module()
    moge.encoder = nn.Linear(2, 2)
    for name in ("neck", "points_head", "normal_head", "mask_head", "scale_head"):
        setattr(moge, name, nn.Linear(4, 4))
    foundations = nn.Module()
    foundations.moge = moge
    model = SimpleNamespace(foundations=foundations, _runtime_device=torch.device("cpu"))
    freed = drop_unused_foundation_parts(model)
    assert freed == 5 * (16 + 4)
    assert isinstance(moge.encoder, nn.Linear)
    assert [n for n, _ in moge.named_children()] == ["encoder"]
    assert flushed
    assert drop_unused_foundation_parts(model) == 0  # idempotent
    # A later non-strict load that mentions the dropped weights still works.
    res = foundations.load_state_dict({"moge.neck.weight": torch.zeros(4, 4)}, strict=False)
    assert not any("neck" in k for k in res.missing_keys)
    model.foundations.moge = None
    assert drop_unused_foundation_parts(model) == 0


# --------------------------------------------------------------------------
# 6. parallel EXR writes
# --------------------------------------------------------------------------

def _frames(n, channels=3, size=(16, 24)):
    rng = np.random.default_rng(7)
    return rng.random((n, *size, channels), dtype=np.float32) * 3.0


def _write_sequence(directory, workers, frames, channels=3):
    writer = ExrSequenceWriter(str(directory), 24.0, (frames.shape[2], frames.shape[1]),
                               channels=channels, workers=workers, frame_name="clip")
    for start in range(0, len(frames), 3):
        writer.write_many(frames[start:start + 3])
    writer.release()
    return writer


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_exr_workers_produce_identical_bytes(tmp_path, channels):
    frames = _frames(9, channels)
    w1 = _write_sequence(tmp_path / "w1", 1, frames, channels)
    w4 = _write_sequence(tmp_path / "w4", 4, frames, channels)
    assert w1.written_frames == w4.written_frames == 9
    names1 = sorted(p.name for p in (tmp_path / "w1").iterdir())
    assert names1 == sorted(p.name for p in (tmp_path / "w4").iterdir())
    assert len(names1) == 9
    for name in names1:
        assert (tmp_path / "w1" / name).read_bytes() == (tmp_path / "w4" / name).read_bytes()


def test_exr_default_workers_is_bounded(tmp_path):
    writer = ExrSequenceWriter(str(tmp_path / "d"), 24.0, (24, 16), workers=None)
    writer.release()
    assert 1 <= writer.workers <= 4
    with pytest.raises(ValueError):
        ExrSequenceWriter(str(tmp_path / "e"), 24.0, (24, 16), workers=0)


def test_exr_abort_waits_for_inflight_writes(tmp_path, monkeypatch):
    real = cv2.imwrite
    started, active, finished = threading.Event(), [0], []
    lock = threading.Lock()

    def slow(path, frame, params):
        with lock:
            active[0] += 1
        started.set()
        time.sleep(0.3)
        ok = real(path, frame, params)
        with lock:
            active[0] -= 1
            finished.append(path)
        return ok

    monkeypatch.setattr(video_io.cv2, "imwrite", slow)
    writer = ExrSequenceWriter(str(tmp_path / "abort"), 24.0, (24, 16), workers=3,
                               frame_name="clip")
    writer.write_many(_frames(3))
    assert started.wait(5)
    writer.release(abort=True)
    assert active[0] == 0  # nothing still writing once abort returns
    assert writer.written_frames == len(finished)
    assert not writer.thread.is_alive()


def test_exr_failing_write_surfaces_error_and_counts_only_completed(tmp_path, monkeypatch):
    real = cv2.imwrite

    def flaky(path, frame, params):
        if path.endswith("clip_000001.exr"):
            return False
        return real(path, frame, params)

    monkeypatch.setattr(video_io.cv2, "imwrite", flaky)
    writer = ExrSequenceWriter(str(tmp_path / "fail"), 24.0, (24, 16), workers=4,
                               frame_name="clip")
    with pytest.raises(RuntimeError, match="cv2.imwrite failed"):
        writer.write_many(_frames(4))
        writer.release()
    with pytest.raises(RuntimeError, match="cv2.imwrite failed"):
        writer.release()
    assert writer.written_frames <= 3
    assert writer.written_frames == len(list((tmp_path / "fail").glob("*.exr")))
