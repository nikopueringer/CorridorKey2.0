"""Upstream's automatic window choice with the fork's extra stage-2 memory (CPU: the GPU's free memory is faked)."""
import torch

from corridorkey import runtime as RT


def choose(monkeypatch, free_gb, extra_per_mp, hw=(2048, 2048)):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(free_gb * 2**30), int(96 * 2**30)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    cfg = RT.InferenceConfig(auto_vram=True, stage2_extra_gb_per_mp=extra_per_mp)
    RT.apply_auto_vram(cfg, hw, 200)
    return cfg.hann_chunk, cfg.low_vram


def test_no_extra_is_upstream(monkeypatch):
    want = RT.select_vram_profile((2048, 2048), 200, 20.0)[:3:2]
    assert choose(monkeypatch, 20.0, 0.0) == (want[0], want[1])


def test_refiner_memory_counts_in_normal_mode_only(monkeypatch):
    """The refiner sits beside stage 1's window only in normal mode (low-VRAM runs stage 2 in its own phase, the
    refiner in stripes), so it must not push a 2048 clip from a large low-VRAM window to a small normal one."""
    extra = 1.2 * 2048 * 2048 / 1e6                     # REFINER_GB_PER_MP at 2048 x 2048
    for free in (8.0, 12.0, 16.0, 20.0, 24.0, 32.0, 48.0):
        chunk, low = choose(monkeypatch, free, 1.2)
        stock_chunk, _ = choose(monkeypatch, free, 0.0)
        assert chunk <= stock_chunk
        if not low:                                     # a normal-mode window leaves room for the refiner
            est = RT.estimate_peak_vram_gb(2048 * 2048 / 1e6, chunk, False)
            assert est * RT._VRAM_MARGIN_SCALE + RT._VRAM_MARGIN_GB + extra <= free
    assert choose(monkeypatch, 16.0, 1.2) == (24, True)  # was (8, False) when the refiner shrank every budget
    assert choose(monkeypatch, 8.0, 1.2) == (8, True)    # was a single-frame window
