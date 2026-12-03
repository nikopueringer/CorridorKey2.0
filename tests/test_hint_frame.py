"""Reference-frame hint: window order, backward carry, runtime wiring."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

import corridorkey.runtime as runtime
from corridorkey.video_io import WriterConfig, window_starts

H = W = 64


class _Stage1(nn.Module):
    """Records every call; baton = frame value, aux = 0.1 * call number."""
    d_16 = 1
    cradio_dim = 1

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.calls = []

    def forward(self, rgb, hint, moge, cradio_feat=None, rvm_feat=None,
                t_stride=1.0, hint_quality=None, return_bottleneck=True,
                aux_start=0, aux_end=None, aux_alpha_only=False):
        n = len(self.calls) + 1
        t0 = int(round(float(rgb[0, 0, 0, 0, 0]) * 1000))
        T = rgb.shape[1]
        self.calls.append({
            "t0": t0, "T": T,
            "hint": hint[0, :, 0, 0, 0].float().clone(),
            "quality": hint_quality[0].float().clone(),
            "features": moge[0, :, 0, 0, 0].float().clone(),
        })
        baton = rgb[:, :, :1, ::16, ::16].float()
        aux = torch.full((1, T, 1, H // 16, W // 16), 0.1 * n)
        return {"baton": baton, "aux": aux[:, aux_start:aux_end] if aux_start is not None else None}


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = _Stage1()


class _Reader:
    """Forward-only like the real sequential readers. Frame t = t / 1000."""
    instances = []

    def __init__(self, _source, meta):
        self.low = 0
        self.skipped = 0
        _Reader.instances.append(self)

    def skip_to(self, t):
        self.skipped = max(self.skipped, t)
        self.low = max(self.low, t)

    def window(self, t0, t1):
        assert t0 >= self.low, f"window {t0} requested after {self.low}"
        self.low = t0
        frames = torch.stack([torch.full((3, H, W), t / 1000.0) for t in range(t0, t1)])
        return frames, frames, frames

    def close(self):
        pass


def _stream(tmp_path, T, chunk, stride, *, hint_index=None, hint_value=0.7,
            carry=True, on_baton=None, cached_foundations=False):
    model = _Model()
    meta = {"num_frames": T, "shape_hw": (H, W)}
    paths = {
        "moge": str(tmp_path / "moge.f32"), "moge_shape": (T, 1, 1, 1),
        "cradio": str(tmp_path / "cradio.f32"), "cradio_shape": (T, 1, 1, 1),
    }
    for key in ("moge", "cradio"):
        np.memmap(paths[key], dtype=np.float32, mode="w+", shape=(T, 1, 1, 1)).flush()
    if cached_foundations:
        class Foundations(nn.Module):
            def forward(self, *, rgb_cradio, rgb_moge):
                values = rgb_cradio[:, :1, :1, :1]
                model.stage1.foundation_frames.extend(round(float(v) * 1000) for v in values.flatten())
                return {"cradio": values, "moge": rgb_moge[:, :1, :1, :1]}
        model.foundations = Foundations()
        model.stage1.foundation_frames = []
        paths = None
    baton_path = tmp_path / "baton.f16"
    kwargs = {}
    if hint_index is not None:
        kwargs["initial_hint_index"] = hint_index
    runtime.hann_stage1_stream(
        model, "unused", meta, reader_cls=_Reader, reader_kind="frame_dir",
        chunk=chunk, stride=stride, baton_path=baton_path,
        initial_hint=(torch.full((1, H, W), hint_value) if hint_index is not None
                      else None),
        initial_hint_quality=0.9, full_hint_video_path=None, full_hint_quality=0.9,
        rvm_path=None, foundation_paths=paths, carry_hint_from_aux=carry,
        carry_hint_quality=0.5, on_baton_frames=on_baton, **kwargs)
    batons = None
    if on_baton is None:
        # Do not keep a mapping alive across subsequent calls which recreate
        # the same fixture file: Windows cannot truncate an open mapping.
        batons = np.asarray(np.memmap(baton_path, dtype=np.float16, mode="r",
                                      shape=(T, 1, H // 16, W // 16))).copy()
    if cached_foundations:
        assert sorted(model.stage1.foundation_frames) == list(range(T))
    return model.stage1.calls, batons


def test_reference_window_order():
    starts = window_starts(12, 4, 2)  # 0 2 4 6 8
    order, first = runtime.reference_window_order(starts, 4, 12, 6)
    assert first == 2  # window [4:8) is the first to contain frame 6
    assert order == [2, 3, 4, 1, 0]
    order, first = runtime.reference_window_order(starts, 4, 12, 11)
    assert (first, order) == (4, [4, 3, 2, 1, 0])
    # A short clip is a single window.
    assert runtime.reference_window_order([0], 8, 5, 3) == ([0], 0)
    # Final window is shifted back to end at T_all.
    starts = window_starts(11, 4, 3)  # 0 3 6 7
    order, first = runtime.reference_window_order(starts, 4, 11, 5)
    assert order[0] == first == 1 and sorted(order) == [0, 1, 2, 3]


def test_index_zero_is_forward_and_matches_default(tmp_path):
    frames_default, frames_zero = {}, {}
    sink_default = lambda items: frames_default.update({t: f.copy() for t, f, _m in items})
    sink_zero = lambda items: frames_zero.update({t: f.copy() for t, f, _m in items})
    calls_a, _ = _stream(tmp_path, 10, 4, 2, on_baton=sink_default)
    calls_b, _ = _stream(tmp_path, 10, 4, 2, hint_index=0, on_baton=sink_zero)
    assert [c["t0"] for c in calls_a] == [0, 2, 4, 6]
    assert [c["t0"] for c in calls_b] == [0, 2, 4, 6]
    assert sorted(frames_default) == list(range(10)) == sorted(frames_zero)
    for t in range(10):
        np.testing.assert_array_equal(frames_default[t], frames_zero[t])
        assert float(frames_zero[t].mean()) == pytest.approx(t / 1000.0, abs=1e-3)
    # Hint only in the first window at j=0; forward carry elsewhere.
    assert calls_b[0]["hint"][0] == pytest.approx(0.7, abs=2e-2)
    assert calls_b[0]["quality"][0] == pytest.approx(0.9, abs=2e-2)
    assert calls_b[1]["hint"][0] == pytest.approx(0.1 * 1, abs=2e-2)  # aux of window 0
    assert calls_b[1]["quality"][0] == pytest.approx(0.5, abs=2e-2)


def test_zero_index_hint_matches_unhinted_values_without_hint_index(tmp_path):
    """Explicit 0 and the default share the identical forward hint pattern."""
    calls_a, _ = _stream(tmp_path, 8, 4, 2, hint_index=None, on_baton=lambda items: None)
    calls_b, _ = _stream(tmp_path, 8, 4, 2, hint_index=0, on_baton=lambda items: None)
    # Without an initial hint the first window has no hint at all.
    assert calls_a[0]["quality"].tolist() == [-1.0] * 4
    assert calls_b[0]["quality"][0] > 0


def test_reference_frame_order_hints_and_memmap(tmp_path):
    T, chunk, stride, k = 12, 4, 2, 6
    calls, batons = _stream(tmp_path, T, chunk, stride, hint_index=k)
    assert [c["t0"] for c in calls] == [4, 6, 8, 2, 0]
    # Every frame was written exactly with its own value.
    for t in range(T):
        assert float(batons[t].mean()) == pytest.approx(t / 1000.0, abs=1e-3)
    by_t0 = {c["t0"]: c for c in calls}
    n = {c["t0"]: i + 1 for i, c in enumerate(calls)}  # call number -> aux 0.1 * n
    tol = dict(abs=2e-2)  # bf16 hint tensors
    # Windows containing the reference frame carry the initial hint at local k - t0.
    for t0 in (4, 6):
        j = k - t0
        assert by_t0[t0]["hint"][j] == pytest.approx(0.7, **tol)
        assert by_t0[t0]["quality"][j] == pytest.approx(0.9, **tol)
    # Forward carry elsewhere: window 6 frames 6,7 come from window 4's aux, but frame 6 is
    # the reference so the initial hint wins; frame 7 is carried.
    assert by_t0[6]["hint"][1] == pytest.approx(0.1 * n[4], **tol)
    assert by_t0[6]["quality"][1] == pytest.approx(0.5, **tol)
    # Window 8 gets frames 8,9 from window 6.
    assert by_t0[8]["hint"][0] == pytest.approx(0.1 * n[6], **tol)
    # Backward carry: window 2 [2:6) shares 4,5 with window 4 -> hints from its aux.
    assert by_t0[2]["hint"][2] == pytest.approx(0.1 * n[4], **tol)
    assert by_t0[2]["hint"][3] == pytest.approx(0.1 * n[4], **tol)
    assert by_t0[2]["quality"][2] == pytest.approx(0.5, **tol)
    assert by_t0[2]["quality"][0] < 0 and by_t0[2]["quality"][1] < 0 or \
        by_t0[2]["quality"][0] == by_t0[2]["quality"][1]
    # Window 0 [0:4) shares 2,3 with window 2.
    assert by_t0[0]["hint"][2] == pytest.approx(0.1 * n[2], **tol)
    assert by_t0[0]["quality"][2] == pytest.approx(0.5, **tol)
    # The initial hint is not placed in windows that do not contain the frame.
    assert not (by_t0[0]["hint"].sub(0.7).abs() < 2e-2).any()
    assert (by_t0[0]["hint"][:2] == 0).all()


def test_reference_frame_without_carry_places_only_initial_hint(tmp_path):
    calls, batons = _stream(tmp_path, 12, 4, 2, hint_index=9, carry=False)
    for c in calls:
        present = (c["quality"] > 0).nonzero().flatten().tolist()
        assert present == ([9 - c["t0"]] if c["t0"] <= 9 < c["t0"] + 4 else [])
    assert batons.shape[0] == 12


def test_reference_frame_edges_and_short_clip(tmp_path):
    for k in (0, 1, 5, 11):
        calls, batons = _stream(tmp_path, 12, 4, 2, hint_index=k)
        for t in range(12):
            assert float(batons[t].mean()) == pytest.approx(t / 1000.0, abs=1e-3)
        # Window count unchanged: each window exactly once.
        assert sorted(c["t0"] for c in calls) == window_starts(12, 4, 2)
    # Single window shorter than chunk.
    calls, batons = _stream(tmp_path, 3, 8, 4, hint_index=2)
    assert len(calls) == 1 and calls[0]["quality"][2] > 0


def test_reference_frame_reopens_reader_for_backward_windows(tmp_path):
    _Reader.instances.clear()
    _stream(tmp_path, 12, 4, 2, hint_index=6)
    # Forward windows 4,6,8 share one reader (skipped to 4); 2 and 0 reopen it.
    assert len(_Reader.instances) == 3
    assert [r.skipped for r in _Reader.instances][1:] == [2, 0]


def test_reference_frame_validation(tmp_path):
    with pytest.raises(ValueError, match="memmap"):
        _stream(tmp_path, 8, 4, 2, hint_index=3, on_baton=lambda items: None)
    with pytest.raises(ValueError, match="outside"):
        _stream(tmp_path, 8, 4, 2, hint_index=8)


# ---------------------------------------------------------------- runtime wiring

class _Stage2(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.seen = []

    def forward(self, rgb, baton):
        self.seen.append(float(baton[0, 0, 0, 0, 0]))
        b, t, _, h, w = rgb.shape
        out = torch.zeros((b, t, 4, h, w), device=rgb.device) + self.anchor
        out[:, :, 0] = baton[0, 0, 0, 0, 0]
        return out


class _RtModel(nn.Module):
    def __init__(self):
        super().__init__()
        self._runtime_device = torch.device("cpu")
        self.foundations = nn.Module()
        self.foundations.rvm = None
        self.stage1 = nn.Module()
        self.stage1.d_16 = 1
        self.stage2 = _Stage2()


def _source(path: Path, count):
    path.mkdir(parents=True)
    for index in range(count):
        assert cv2.imwrite(str(path / f"frame_{index:04d}.png"),
                           np.full((16, 16, 3), 10 + index, np.uint8))
    return path


def _matte(path: Path):
    assert cv2.imwrite(str(path), np.full((16, 16), 255, np.uint8))
    return path


def _cfg(tmp_path, **kw):
    return runtime.InferenceConfig(
        hann_chunk=2, hann_stride=1, shape_quantum=1, outputs={"alpha"},
        output_format="exr", exr_dtype="float", frame_dir_fps=25,
        temp_dir=tmp_path / "temp", **kw)


def _install(monkeypatch, record):
    def fake_hann(_model, _source, meta, *, on_baton_frames, baton_path,
                  initial_hint, initial_hint_index=0, **_kw):
        record.update(index=initial_hint_index, on_baton=on_baton_frames,
                      hint=initial_hint is not None)
        T = meta["num_frames"]
        if on_baton_frames is None:
            fp = np.memmap(baton_path, dtype=np.float16, mode="w+", shape=(T, 1, 1, 1))
            for t in range(T):
                fp[t] = float(t + 1)
            fp.flush()
        else:
            on_baton_frames([(t, np.full((1, 1, 1), t + 1, np.float16),
                              torch.zeros((3, 16, 16), dtype=torch.bfloat16))
                             for t in range(T)])

    monkeypatch.setattr(runtime, "hann_stage1_stream", fake_hann)


def _run(model, source, out, cfg, matte=None):
    return runtime.run_inference(
        model, str(source), str(out), cfg, WriterConfig(),
        initial_hint_path=str(matte) if matte else None, hint_video_path=None)


def test_runtime_reference_frame_uses_memmap_stage2_loop(monkeypatch, tmp_path):
    record = {}
    _install(monkeypatch, record)
    source, matte = _source(tmp_path / "src", 5), _matte(tmp_path / "m.png")
    model = _RtModel()
    snapshot = _run(model, source, tmp_path / "out", _cfg(tmp_path, hint_frame=3), matte)
    assert record["index"] == 3 and record["on_baton"] is None and record["hint"]
    assert model.stage2.seen == [1.0, 2.0, 3.0, 4.0, 5.0]  # in order, all frames
    assert len(list(snapshot["alpha"].glob("*.exr"))) == 5
    assert snapshot.entries["alpha"]["render_settings"]["hint_frame"] == 3


def test_runtime_default_keeps_streaming_path(monkeypatch, tmp_path):
    record = {}
    _install(monkeypatch, record)
    source, matte = _source(tmp_path / "src", 4), _matte(tmp_path / "m.png")
    model = _RtModel()
    snapshot = _run(model, source, tmp_path / "out", _cfg(tmp_path), matte)
    assert record["index"] == 0 and callable(record["on_baton"])
    assert snapshot.entries["alpha"]["render_settings"]["hint_frame"] == 0
    # An explicit absolute frame equal to the first processed frame is index 0.
    record.clear()
    _run(_RtModel(), source, tmp_path / "out2", _cfg(tmp_path, hint_frame=0), matte)
    assert record["index"] == 0 and callable(record["on_baton"])


def test_runtime_hint_frame_is_absolute_with_start_frame(monkeypatch, tmp_path):
    record = {}
    _install(monkeypatch, record)
    source, matte = _source(tmp_path / "src", 8), _matte(tmp_path / "m.png")
    cfg = _cfg(tmp_path, start_frame=2, num_frames=4, hint_frame=4)
    snapshot = _run(_RtModel(), source, tmp_path / "out", cfg, matte)
    assert record["index"] == 2
    assert snapshot.entries["alpha"]["render_settings"]["hint_frame"] == 4


def test_runtime_hint_frame_errors(monkeypatch, tmp_path):
    _install(monkeypatch, {})
    source, matte = _source(tmp_path / "src", 6), _matte(tmp_path / "m.png")
    with pytest.raises(ValueError, match="outside the processed range"):
        _run(_RtModel(), source, tmp_path / "o1",
             _cfg(tmp_path, start_frame=2, num_frames=3, hint_frame=5), matte)
    with pytest.raises(ValueError, match="outside the processed range"):
        _run(_RtModel(), source, tmp_path / "o2",
             _cfg(tmp_path, start_frame=2, hint_frame=1), matte)
    with pytest.raises(ValueError, match="needs a first-frame hint"):
        _run(_RtModel(), source, tmp_path / "o3", _cfg(tmp_path, hint_frame=1))
    with pytest.raises(ValueError, match="hint_frame"):
        _cfg(tmp_path, hint_frame=-2).validate()


def test_infer_cli_hint_frame_validation(monkeypatch, tmp_path, capsys):
    import infer
    base = ["infer.py", "--input", str(tmp_path / "in"), "--output_dir", str(tmp_path / "o")]

    def run(*extra):
        monkeypatch.setattr(sys, "argv", base + list(extra))
        with pytest.raises(SystemExit):
            infer.main()
        return capsys.readouterr().err

    assert "needs --hint_first_frame" in run("--hint_frame", "3")
    assert "before --start_frame" in run(
        "--hint_frame", "3", "--hint_first_frame", "m.png", "--start_frame", "5")
    assert "past the processed range" in run(
        "--hint_frame", "9", "--hint_first_frame", "m.png",
        "--start_frame", "5", "--num_frames", "2")
    assert "explicit --start_frame" in run(
        "--hint_frame", "9", "--hint_first_frame", "m.png", "--start_mode", "middle")
    assert ">= 0" in run("--hint_frame", "-5")


@pytest.mark.parametrize("hint_index", [None, 0, 1, 6, 11])
@pytest.mark.parametrize("chunk,stride", [(4,2),(5,2),(4,4)])
def test_foundation_cache_visits_each_frame_once_in_both_directions(tmp_path, monkeypatch, hint_index, chunk, stride):
    monkeypatch.setattr(runtime, "_build_foundation_inputs", lambda x: (x,x))
    calls,_ = _stream(tmp_path,12,chunk,stride,hint_index=hint_index,cached_foundations=True)
    for c in calls:
        torch.testing.assert_close(c["features"], torch.arange(c["t0"],c["t0"]+c["T"]).float()/1000,
                                   atol=1e-5,rtol=1e-5)
