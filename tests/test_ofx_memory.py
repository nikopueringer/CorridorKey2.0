from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ofx.worker import Engine, frame_config


def test_single_frame_mps_worker_keeps_spatial_memory_bounded(tmp_path):
    for low in (False, True):
        mps = frame_config(torch.device("mps"), tmp_path, True, 1.0, low)
        assert (mps.hann_chunk, mps.hann_stride) == (1, 1)
        assert mps.low_vram is low and not mps.auto_vram
        assert mps.low_vram_foundation_chunk == mps.low_vram_swin_window_batch == 1
        assert mps.low_vram_mlp_chunk_tokens == 4096
        assert mps.low_vram_full_attn_query_chunk_tokens == 128
        assert mps.frame_dir_linear and mps.despill_strength == 0.0
        assert mps.outputs == {"cutout"} and mps.exr_dtype == "float"
    cuda = frame_config(torch.device("cuda"), tmp_path, False, 0.5, True)
    assert cuda.low_vram_foundation_chunk == 4
    assert cuda.low_vram_swin_window_batch == 16
    assert cuda.low_vram_full_attn_query_chunk_tokens == 2048
    assert cuda.model_scale == 0.5 and not cuda.frame_dir_linear


def test_normal_mode_is_default(tmp_path):
    cfg = frame_config(torch.device("cuda"), tmp_path, True)
    assert not cfg.low_vram and cfg.model_scale == 1.0


class FakeStage(torch.nn.Module):
    def __init__(self, log, name):
        super().__init__()
        self.log, self.name = log, name
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def cpu(self):
        self.log.append(f"{self.name}.cpu")
        return super().cpu()


def fake_engine(monkeypatch, tmp_path, device_type):
    import cv2
    import corridorkey.device as device_module
    import corridorkey.runtime as runtime

    log = []
    model = SimpleNamespace(
        foundations=FakeStage(log, "foundations"), stage1=FakeStage(log, "stage1"),
        stage2=FakeStage(log, "stage2"))
    model.foundations.rvm = None
    engine = Engine.__new__(Engine)
    engine._cache = OrderedDict()
    engine.device = torch.device(device_type)
    engine.model = model
    engine._chunking = None
    out = tmp_path / "out"
    out.mkdir()
    (out / "frame.exr").touch()

    def fake_run(model, source, destination, cfg, writer, **kwargs):
        log.append(f"run:low_vram={cfg.low_vram}:scale={cfg.model_scale}:despill={cfg.despill_strength}")
        return {"cutout": out}

    result = np.zeros((2, 3, 4), dtype=np.float32)
    monkeypatch.setattr(runtime, "run_inference", fake_run)
    monkeypatch.setattr(runtime, "WriterConfig", lambda: None)
    monkeypatch.setattr(runtime, "configure_low_vram_inference",
                        lambda m, cfg: log.append(f"chunk:{cfg.low_vram_mlp_chunk_tokens}"))
    monkeypatch.setattr(device_module, "empty_cache", lambda device: log.append("empty_cache"))
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: True)
    monkeypatch.setattr(cv2, "imread", lambda *a, **k: result)
    return engine, log


def key(engine, pixel, **kwargs):
    pixels = np.full((2, 3, 4), pixel, dtype=np.float32)
    return engine.key(pixels, True, 0.5, **kwargs)


def test_normal_mode_keeps_weights_resident(monkeypatch, tmp_path):
    engine, log = fake_engine(monkeypatch, tmp_path, "cuda")
    key(engine, 1.0)
    key(engine, 2.0)
    assert log == ["run:low_vram=False:scale=1.0:despill=0.0"] * 2
    assert not any(entry.endswith(".cpu") or entry == "empty_cache" for entry in log)


def test_low_memory_mode_offloads_and_empties_cache(monkeypatch, tmp_path):
    engine, log = fake_engine(monkeypatch, tmp_path, "cuda")
    key(engine, 1.0, low_memory=True)
    assert log[:3] == ["stage1.cpu", "stage2.cpu", "empty_cache"]
    assert "run:low_vram=True:scale=1.0:despill=0.0" in log and log[-1] == "empty_cache"


def test_switching_between_modes_resets_chunking(monkeypatch, tmp_path):
    engine, log = fake_engine(monkeypatch, tmp_path, "cuda")
    key(engine, 1.0, low_memory=True)
    log.clear()
    key(engine, 2.0)  # normal after low-memory on CUDA: unbounded chunking again
    assert log == ["chunk:0", "run:low_vram=False:scale=1.0:despill=0.0"]
    log.clear()
    key(engine, 3.0)
    assert not any(entry.startswith("chunk") for entry in log)


def test_mps_normal_mode_bounds_attention_without_offloading(monkeypatch, tmp_path):
    engine, log = fake_engine(monkeypatch, tmp_path, "mps")
    key(engine, 1.0, model_scale=0.5)
    key(engine, 2.0)
    assert log == ["chunk:4096", "run:low_vram=False:scale=0.5:despill=0.0",
                   "run:low_vram=False:scale=1.0:despill=0.0"]


def test_temporal_window_is_one_hann_window_and_returns_centre(monkeypatch, tmp_path):
    import cv2
    import corridorkey.runtime as runtime

    engine, log = fake_engine(monkeypatch, tmp_path, "cuda")
    (tmp_path / "out" / "frame.exr").unlink()
    names = [f"cutout_{i:06d}.exr" for i in range(5)]
    for name in names:
        (tmp_path / "out" / name).touch()
    written, configs, reads = [], [], []
    monkeypatch.setattr(cv2, "imwrite", lambda path, image: written.append(Path(path).name) or True)

    def fake_run(model, source, destination, cfg, writer, **kwargs):
        configs.append((cfg.hann_chunk, cfg.hann_stride, cfg.auto_vram))
        return {"cutout": tmp_path / "out"}

    def fake_read(path, flags):
        reads.append(Path(path).name)
        return np.full((2, 3, 4), len(reads), dtype=np.float32)

    monkeypatch.setattr(runtime, "run_inference", fake_run)
    monkeypatch.setattr(cv2, "imread", fake_read)
    frames = [np.full((2, 3, 4), v, dtype=np.float32) for v in range(5)]
    engine.key(frames[2], True, 0.0, context=frames, centre=2)
    assert written == [f"frame_{i:04d}.exr" for i in range(5)]
    # One un-overlapped window of exactly N frames, never resized by auto VRAM.
    assert configs == [(5, 5, False)]
    assert reads == [names[2]]  # only the centre output is read back
