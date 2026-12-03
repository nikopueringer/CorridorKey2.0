from __future__ import annotations

import gc
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import color_utils as cu
from . import despill as despill_mod
from .foundations import drop_unused_foundation_parts
from .model import CorridorKeyV3
from .device import area_resize, empty_cache, memory_budget_gb, model_device, synchronize
from .estimates import (  # noqa: F401  (re-exported; torch-free module)
    _VRAM_MARGIN_GB,
    _VRAM_MARGIN_SCALE,
    _VRAM_PEAK_GB,
    _interp,
    estimate_peak_vram_gb,
    estimate_render_requirements,
    select_vram_profile,
)
from .mps_attention import available as native_attention_available
from .mps_linear import preserve_mps_linear_bias
from .outputs import OutputSnapshot, OutputTransaction, contained_path, merge_manifest, validate_destination
from .video_io import (
    ExrSequenceWriter,
    RandomWindowReader,
    ThreadedVideoWriter,
    WriterConfig,
    apply_linear_adjust,
    frame_paths,
    has_linear_adjust,
    iter_frame_dir_chunks,
    iter_video_frame_chunks,
    load_initial_hint_frame,
    make_checker,
    make_hint_reader,
    none_path,
    probe_frame_dir_meta,
    probe_video_meta,
    ceil_to_multiple,
    raw_clip_name,
    scaled_hw,
    safe_remove,
    taper_weights,
    window_starts,
    validate_hann_window,
    SequentialFrameDirWindowReader,
    SequentialVideoWindowReader,
)


@dataclass
class RuntimePaths:
    package_root: Path
    weights: Path
    foundation_stats: Path
    rvm_ckpt: Path
    moge_checkpoint: Path
    cradio_dir: Path

    @staticmethod
    def _resolve_user_or_package_path(root: Path, value, default: str) -> Path:
        if value is None:
            return (root / default).resolve()
        path = Path(value)
        if path.is_absolute():
            return path.resolve()
        cwd_path = (Path.cwd() / path).resolve()
        if cwd_path.exists():
            return cwd_path
        return (root / path).resolve()

    @staticmethod
    def _prefer_safetensors(root: Path, stem: str) -> str:
        # Legacy pickle .pt files are still accepted if that is all that is present.
        if not (root / f"{stem}.safetensors").exists() and (root / f"{stem}.pt").exists():
            return f"{stem}.pt"
        return f"{stem}.safetensors"

    @classmethod
    def from_package(cls, package_root: str | os.PathLike,
                     weights: str | os.PathLike | None = None):
        # Packaged apps keep model downloads outside the application bundle.
        root = Path(os.environ.get("CORRIDORKEY_ASSET_ROOT") or package_root).expanduser().resolve()
        return cls(
            package_root=Path(package_root).resolve(),
            weights=cls._resolve_user_or_package_path(
                root, weights, cls._prefer_safetensors(root, "weights/corridorkey_v2")),
            foundation_stats=(
                root / cls._prefer_safetensors(root, "weights/foundation_stats")).resolve(),
            rvm_ckpt=(root / "vfms/rvm/pretrain_rvm_small16_256_204031069.npz").resolve(),
            moge_checkpoint=(root / "vfms/moge/model.pt").resolve(),
            cradio_dir=(root / "vfms/cradio/C-RADIOv4-SO400M").resolve(),
        )

    def validate(self) -> None:
        missing = [
            p for p in (
                self.weights, self.foundation_stats, self.rvm_ckpt,
                self.moge_checkpoint, self.cradio_dir,
            )
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "missing runtime asset(s): " + ", ".join(str(p) for p in missing)
                + "\nRun `python scripts/download_weights.py` to fetch them.")


@dataclass
class InferenceConfig:
    hann_chunk: int = 80
    hann_stride: int = 40
    carry_hint: bool = True
    hint_quality: float = 0.95
    carry_hint_quality: float = 0.95
    shape_quantum: int = 128
    model_scale: float = 1.0
    num_frames: int = -1
    start_mode: str = "begin"
    # >= 0 selects the explicit range [start_frame, start_frame + num_frames)
    # (num_frames <= 0: to the end) and overrides start_mode.
    start_frame: int = -1
    # Absolute 0-based source frame the first-frame hint matte belongs to;
    # -1 is the first processed frame. The hint propagates both ways from it.
    hint_frame: int = -1
    seed: int = 0
    low_vram: bool = False
    # Pick hann_chunk/hann_stride/low_vram per clip from free GPU memory.
    auto_vram: bool = False
    # Written by apply_auto_vram: the estimate of the chosen profile, and (after
    # an out-of-memory failure) the estimate that profile must stay below.
    vram_estimate_gb: float | None = None
    vram_ceiling_gb: float | None = None
    # Threads that compress/write EXR frames per output (None: min(4, CPUs)).
    exr_workers: int | None = None
    low_vram_foundation_chunk: int = 4
    low_vram_mlp_chunk_tokens: int = 65536
    low_vram_enc_frame_chunk: int = 1
    low_vram_swin_window_batch: int = 16
    low_vram_full_attn_query_chunk_tokens: int = 2048
    stage2_batch: int = 1
    outputs: set[str] = field(default_factory=lambda: {"alpha", "fg"})
    temp_dir: Path = Path(tempfile.gettempdir()) / "corridorkey_v2"
    linear_brightness: float = 1.0
    linear_contrast: float = 1.0
    linear_contrast_pivot: float = 0.18
    frame_dir_fps: float = 24.0
    frame_dir_linear: bool = False
    cutout_linear: bool = False
    despill_strength: float = 0.5
    despill_color: str = "auto"      # auto | green | blue
    despill_method: str = "average"  # average | max | min
    # Multiply Cutout RGB by alpha (EXR and ProRes 4444). Default is straight.
    cutout_premultiplied: bool = False
    output_format: str = "video"
    preview_format: str = "match"
    exr_dtype: str = "half"
    input_color_space: str = "legacy"
    color_output: str = "processed_working"
    input_range: str = "auto"
    display_mapping: str = "legacy"
    mapping_output: str = "sdr"

    def validate(self) -> None:
        from .display_mapping import PRESETS
        try:
            scale = float(self.model_scale)
        except (TypeError, ValueError):
            raise ValueError(f"model_scale must be a number, got {self.model_scale!r}")
        if not math.isfinite(scale) or not 0.25 <= scale <= 1.0:
            raise ValueError(
                f"model_scale must be between 0.25 and 1.0, got {self.model_scale!r}")
        despill_mod.validate(self.despill_color, self.despill_method)
        if int(self.start_frame) < -1:
            raise ValueError(f"start_frame must be >= 0 (or -1 for auto), got {self.start_frame}")
        if int(self.hint_frame) < -1:
            raise ValueError(f"hint_frame must be >= 0 (or -1 for the first frame), got {self.hint_frame}")
        if self.display_mapping not in ("legacy", *PRESETS):
            raise ValueError(f"unsupported display mapping: {self.display_mapping}")
        # Older saved jobs/API callers may still request "all". Keep them
        # compatible, but give the value the current video-only SDR meaning.
        if self.mapping_output == "all":
            self.mapping_output = "sdr"
        if self.mapping_output not in ("off", "sdr"):
            raise ValueError(f"unsupported mapping output scope: {self.mapping_output}")
        validate_hann_window(self.hann_chunk, self.hann_stride)
        if self.output_format not in ("video", "prores", "exr"):
            raise ValueError(f"unsupported output format: {self.output_format}")
        if self.preview_format not in ("video", "match"):
            raise ValueError(f"unsupported preview format: {self.preview_format}")
        if not self.outputs or not self.outputs <= {"alpha", "fg", "checker", "cutout"}:
            raise ValueError("Select at least one supported output")

    def format_for(self, output: str) -> str:
        if output == "checker" and self.preview_format == "video":
            return "video"
        return self.output_format

    def maps_output(self, output: str) -> bool:
        if self.display_mapping == "legacy" or self.mapping_output == "off":
            return False
        # Display mapping is a viewing transform, not an EXR render transform.
        if self.format_for(output) not in {"video", "prores"}:
            return False
        if output == "checker":
            return True
        return output in {"fg", "cutout"} and self.color_output == "processed_working"


def apply_auto_vram(cfg: InferenceConfig, shape_hw, num_frames: int, device="cuda") -> None:
    budget_gb = memory_budget_gb(device)
    chunk, stride, low_vram, estimate = select_vram_profile(
        shape_hw, num_frames, budget_gb, ceiling_gb=cfg.vram_ceiling_gb)
    cfg.hann_chunk, cfg.hann_stride, cfg.low_vram = chunk, stride, low_vram
    cfg.vram_estimate_gb = estimate
    if torch.device(device).type == "mps" and low_vram:
        # CUDA-sized batches retain much larger attention intermediates on MPS.
        # This applies only to automatic memory selection. Explicit Hann or
        # low-VRAM mode retains the user's batch settings.
        for name, limit in (
            ("low_vram_full_attn_query_chunk_tokens", 512),
            ("low_vram_swin_window_batch", 4),
            ("low_vram_mlp_chunk_tokens", 16384),
        ):
            current = getattr(cfg, name)
            if current > 0:
                setattr(cfg, name, min(current, limit))
        if budget_gb < 6:
            # Small unified-memory Macs need smaller *spatial* batches too.
            # These controls preserve attention token sets and model precision.
            native_attention = native_attention_available()
            for name, limit in (
                ("low_vram_foundation_chunk", 1),
                ("low_vram_full_attn_query_chunk_tokens", 512 if native_attention else 128),
                ("low_vram_swin_window_batch", 4 if native_attention else 1),
                ("low_vram_mlp_chunk_tokens", 16384 if native_attention else 4096),
            ):
                current = getattr(cfg, name)
                if current > 0:
                    setattr(cfg, name, min(current, limit))
    estimate_label = "CUDA reference peak" if torch.device(device).type == "mps" else "estimated peak"
    print(f"  Auto VRAM: {budget_gb:.1f} GB available at {shape_hw[1]}x{shape_hw[0]} -> "
          f"hann_chunk={chunk}, hann_stride={stride}, low_vram={low_vram} "
          f"({estimate_label} {estimate:.1f} GB)")
    if estimate * _VRAM_MARGIN_SCALE + _VRAM_MARGIN_GB > budget_gb:
        print("  [WARNING] Even a single-frame window may not fit this GPU at this "
              "resolution. Inference may run out of memory.")


def prepare_runtime_environment(paths: RuntimePaths) -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    moge_root = paths.package_root / "third_party/MoGe"
    if str(moge_root) not in sys.path:
        sys.path.insert(0, str(moge_root))


def _resolve_package_path(paths: RuntimePaths, value: str | None) -> str | None:
    if value is None:
        return None
    p = Path(value)
    if not p.is_absolute():
        p = paths.package_root / p
    return str(p.resolve())


def load_runtime_checkpoint(path: Path) -> dict:
    """Read a runtime checkpoint from .safetensors (preferred) or legacy .pt."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(str(path), framework="pt") as f:
            header = f.metadata() or {}
        return {
            "format": header.get("format"),
            "model_config": json.loads(header.get("model_config", "{}")),
            "metadata": json.loads(header.get("metadata", "{}")),
            "state_dict": load_file(str(path), device="cpu"),
        }
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


_BF16_WEIGHT_MODULES = (
    nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d,
    nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
)


def load_model(paths: RuntimePaths, device: str = "cuda") -> CorridorKeyV3:
    paths.validate()
    prepare_runtime_environment(paths)
    ckpt = load_runtime_checkpoint(paths.weights)
    if ckpt.get("format") != "corridorkey_v2_runtime_checkpoint":
        raise RuntimeError(f"{paths.weights} is not a CorridorKey v2 runtime checkpoint")
    cfg = dict(ckpt["model_config"])
    cfg["cradio_repo"] = str(paths.cradio_dir)
    cfg["moge_checkpoint"] = str(paths.moge_checkpoint)
    cfg["rvm_ckpt"] = str(paths.rvm_ckpt)
    cfg["foundation_stats_path"] = str(paths.foundation_stats)
    cfg["gradient_checkpoint"] = False
    cfg["device"] = device
    cfg["stage1_recurrent_64_sites"] = ()

    print(f"Loading CorridorKey v2 runtime weights: {paths.weights}")
    model = CorridorKeyV3(**cfg)
    model._runtime_device = torch.device(device)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    train_missing = [k for k in missing if not k.startswith("foundations.")]
    train_unexpected = [k for k in unexpected if not k.startswith("foundations.")]
    if train_missing or train_unexpected:
        raise RuntimeError(
            "runtime checkpoint did not match model: "
            f"missing={train_missing[:8]} unexpected={train_unexpected[:8]}")
    print(f"  loaded weights; omitted frozen foundation tensors={len(missing)}")
    model.eval()
    model.requires_grad_(False)
    if torch.device(device).type == "mps":
        count = preserve_mps_linear_bias(model)
        print(f"  Metal Linear bias compatibility enabled for {count} layers")
    # PR #9's storage optimization was validated on CUDA. Preserve PR #15's
    # original storage policy on Metal until same-device parity is established.
    if torch.device(device).type == "cuda":
        for module in model.modules():
            if isinstance(module, _BF16_WEIGHT_MODULES):
                for p in module.parameters(recurse=False):
                    p.data = p.data.to(torch.bfloat16)
    del ckpt
    # FrozenFoundations only calls moge.encoder; free the neck and heads.
    drop_unused_foundation_parts(model)
    return model


def configure_low_vram_inference(model, cfg: InferenceConfig):
    model.stage1.low_vram_enc_frame_chunk = max(0, int(cfg.low_vram_enc_frame_chunk))
    spatial_batches = model_device(model).type == "mps"
    if spatial_batches and native_attention_available():
        print("  Native MPSGraph attention enabled for chunked full-spatial layers", flush=True)
    for module in model.modules():
        name = module.__class__.__name__
        if name in ("SwiGLU", "FusionLinSwiglu"):
            module.inference_chunk_tokens = max(0, int(cfg.low_vram_mlp_chunk_tokens))
        if name == "SwinAttention3D" or (spatial_batches and name == "SwinAttention2D"):
            module.inference_window_batch = max(0, int(cfg.low_vram_swin_window_batch))
        if name == "CSwinAttention3D" or (spatial_batches and name == "CSwinAttention2D"):
            module.inference_strip_batch = max(0, int(cfg.low_vram_swin_window_batch))
        if name in ("FullSpatialAttention2D", "FullAttention3D"):
            module.inference_query_chunk_tokens = max(
                0, int(cfg.low_vram_full_attn_query_chunk_tokens))


def _build_foundation_inputs(rgb_bt: torch.Tensor):
    B, T, _, H, W = rgb_bt.shape
    flat = rgb_bt.reshape(B * T, 3, H, W)
    rgb_radio = area_resize(flat, size=(H // 4, W // 4))
    H_moge, W_moge = (H * 7) // 32, (W * 7) // 32
    rgb_moge = area_resize(flat, size=(H_moge, W_moge))
    return (
        rgb_radio.reshape(B, T, 3, H // 4, W // 4),
        rgb_moge.reshape(B, T, 3, H_moge, W_moge),
    )


def _next_or_none(iterator):
    try:
        return next(iterator)
    except StopIteration:
        return None


@torch.no_grad()
def precompute_rvm_to_memmap(model, source, meta, rvm_path: Path,
                             *, chunk: int, reader_kind: str):
    assert model.foundations.rvm is not None
    device = next(model.foundations.rvm.parameters()).device
    T_all = int(meta["num_frames"])
    H, W = meta["shape_hw"]
    H_e, W_e = H // 4, W // 4
    D = model.foundations.rvm.embed_dim
    h_e, w_e = H_e // 16, W_e // 16
    print(f"    RVM continuous prepass: T={T_all}, chunk={chunk}, "
          f"input={W_e}x{H_e}, grid={w_e}x{h_e}")
    out = np.memmap(rvm_path, dtype=np.float16, mode="w+",
                    shape=(T_all, D, h_e, w_e))
    mean = model.foundations.rvm_mean.view(1, 1, -1, 1, 1).float().cpu()
    std = model.foundations.rvm_std.view(1, 1, -1, 1, 1).float().cpu().clamp(min=1e-6)
    if reader_kind == "video":
        chunks = iter_video_frame_chunks(str(source), meta, chunk_size=chunk, need_model=False)
    else:
        chunks = iter_frame_dir_chunks(str(source), meta, chunk_size=chunk, need_model=False)
    state = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_next_or_none, chunks)
        while True:
            item = future.result()
            if item is None:
                break
            future = pool.submit(_next_or_none, chunks)
            t0, _model, display = item
            Tc = display.shape[0]
            # Keep Metal uploads synchronous. Asynchronous transfers produced
            # non-finite output pixels in end-to-end inference tests.
            rgb = display.unsqueeze(0).to(device, non_blocking=device.type == "cuda").float()
            rgb_rvm = F.interpolate(
                rgb.reshape(Tc, 3, H, W), size=(H_e, W_e),
                mode="bilinear", align_corners=False,
            ).reshape(1, Tc, 3, H_e, W_e).clamp(0.0, 1.0)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                feats, state = model.foundations.rvm(rgb_rvm, state=state)
            feats_cpu = (feats.float().cpu() - mean) / std
            out[t0:t0 + Tc] = feats_cpu[0].numpy().astype(np.float16)
            del rgb, rgb_rvm, feats, feats_cpu, display
    out.flush()
    del out
    empty_cache(device)


@torch.no_grad()
def precompute_foundations_to_memmap(model, source, meta, prefix: Path,
                                     *, chunk: int, reader_kind: str):
    device = next(model.foundations.parameters()).device
    T_all = int(meta["num_frames"])
    H, W = meta["shape_hw"]
    h64, w64 = H // 64, W // 64
    C_cradio = int(getattr(model.stage1, "cradio_dim", 0) or 0)
    C_moge = int(getattr(model.stage1, "moge_dim", 0) or 0)
    if C_moge <= 0:
        raise RuntimeError("MoGe is required for this model")
    paths = {
        "moge": str(prefix) + "_moge.f32",
        "moge_shape": (T_all, C_moge, h64, w64),
    }
    moge_out = np.memmap(paths["moge"], dtype=np.float32, mode="w+",
                         shape=paths["moge_shape"])
    cradio_out = None
    if C_cradio > 0:
        paths["cradio"] = str(prefix) + "_cradio.f32"
        paths["cradio_shape"] = (T_all, C_cradio, h64, w64)
        cradio_out = np.memmap(paths["cradio"], dtype=np.float32, mode="w+",
                               shape=paths["cradio_shape"])
    print(f"    frozen VFM prepass: T={T_all}, grid={w64}x{h64}, chunk={chunk}")
    if reader_kind == "video":
        chunks = iter_video_frame_chunks(str(source), meta, chunk_size=chunk, need_model=False)
    else:
        chunks = iter_frame_dir_chunks(str(source), meta, chunk_size=chunk, need_model=False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_next_or_none, chunks)
        while True:
            item = future.result()
            if item is None:
                break
            future = pool.submit(_next_or_none, chunks)
            t0, _model, display = item
            Tc = display.shape[0]
            rgb = display.unsqueeze(0).to(device, non_blocking=device.type == "cuda")
            rgb_radio, rgb_moge = _build_foundation_inputs(rgb)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                ff = model.foundations(
                    rgb_cradio=rgb_radio.reshape(Tc, 3, *rgb_radio.shape[-2:]),
                    rgb_moge=rgb_moge.reshape(Tc, 3, *rgb_moge.shape[-2:]),
                )
            moge_out[t0:t0 + Tc] = ff["moge"].float().cpu().numpy()
            if cradio_out is not None:
                cradio_out[t0:t0 + Tc] = ff["cradio"].float().cpu().numpy()
            del rgb, rgb_radio, rgb_moge, ff, display
    moge_out.flush()
    del moge_out
    if cradio_out is not None:
        cradio_out.flush()
        del cradio_out
    empty_cache(device)
    return paths


def _module_device(module):
    for p in module.parameters():
        return p.device
    return None


def _move_if_needed(module, device) -> bool:
    """Move `module` to `device` unless it is already there. True if moved."""
    current = _module_device(module)
    if current is not None and current.type == torch.device(device).type and (
            torch.device(device).index in (None, current.index)):
        return False
    module.to(device)
    return True


def _phase1_setup(model, *, stage1_on_gpu: bool = True):
    device = model_device(model)
    if stage1_on_gpu:
        # Normal mode keeps foundations, stage 1 and stage 2 resident for the
        # whole render (and across calls, e.g. the per-frame OFX worker); only
        # modules left elsewhere by an earlier low-VRAM run are moved.
        _move_if_needed(model.foundations, device)
        if getattr(model.foundations, "rvm", None) is not None:
            _move_if_needed(model.foundations.rvm, device)
        _move_if_needed(model.stage1, device)
        if _move_if_needed(model.stage2, device):
            empty_cache(device)
        return
    # Low-VRAM mode precomputes foundation features first, so stage 1 and
    # stage 2 wait on CPU.
    model.foundations.to(device)
    model.stage1.cpu()
    model.stage2.cpu()
    empty_cache(device)


def _phase2_setup(model):
    device = model_device(model)
    model.foundations.cpu()
    model.stage1.cpu()
    empty_cache(device)
    model.stage2.to(device)
    synchronize(device)


def _close_readers(*readers) -> None:
    """Attempt every close, retaining an inference error already in flight."""
    primary = sys.exc_info()[1]
    errors = []
    for reader in readers:
        if reader is not None:
            try:
                reader.close()
            except Exception as exc:
                errors.append(exc)
    if errors and primary is None:
        raise errors[0]
    for exc in errors:
        print(f"[WARNING] Reader cleanup reported: {exc}")


def reference_window_order(starts: list[int], chunk: int, T_all: int,
                           hint_index: int) -> tuple[list[int], int]:
    """Window run order for a reference frame, and the first window holding it.

    Windows containing the frame run first, forward to the last window; the
    windows before them follow in decreasing order.
    """
    first = next(i for i, t0 in enumerate(starts)
                 if min(t0 + chunk, T_all) > hint_index)
    return list(range(first, len(starts))) + list(range(first - 1, -1, -1)), first


@torch.no_grad()
def hann_stage1_stream(model, source, meta, *, reader_cls, reader_kind: str,
                       chunk: int, stride: int, baton_path: Path,
                       initial_hint, initial_hint_quality: float,
                       full_hint_video_path: str | None,
                       full_hint_quality: float,
                       rvm_path: Path | None,
                       foundation_paths,
                       carry_hint_from_aux: bool,
                       carry_hint_quality: float,
                       on_baton_frames,
                       initial_hint_index: int = 0):
    """Stage-1 Hann windows streamed into batons.

    `initial_hint_index` is the local frame the initial hint belongs to.
    Index 0 is the historical forward-only path. For k > 0 the windows that
    contain k run first (forward, forward carry), then the windows before them
    in decreasing order with backward carry, and batons are written to the
    memmap (`on_baton_frames` must be None).
    """
    device = next(model.stage1.parameters()).device
    T_all = int(meta["num_frames"])
    hint_k = int(initial_hint_index) if initial_hint is not None else 0
    if not 0 <= hint_k < max(T_all, 1):
        raise ValueError(
            f"initial_hint_index {initial_hint_index} is outside 0..{T_all - 1}")
    if hint_k > 0 and on_baton_frames is not None:
        raise ValueError("a reference frame other than the first needs the "
                         "memmap baton path (on_baton_frames=None)")
    H, W = meta["shape_hw"]
    d_16 = model.stage1.d_16
    h16, w16 = H // 16, W // 16
    starts = window_starts(T_all, chunk, stride)
    overlap = max(0, chunk - stride)
    baton_fp16 = None
    if on_baton_frames is None:
        baton_fp16 = np.memmap(baton_path, dtype=np.float16, mode="w+",
                               shape=(T_all, d_16, h16, w16))
    live_acc = {}
    live_w = {}
    if hint_k > 0:
        order, first_hint_window = reference_window_order(
            starts, chunk, T_all, hint_k)
        # Windows still to touch each frame; a frame is final at zero.
        pending = [0] * T_all
        for t0_ in starts:
            for t_ in range(t0_, min(t0_ + chunk, T_all)):
                pending[t_] += 1
    else:
        order, first_hint_window = list(range(len(starts))), 0
        pending = None
    back_cache = {}
    print(f"    Hann stage1: chunk={chunk}, stride={stride}, "
          f"windows={len(starts)}, baton_grid={w16}x{h16}")

    rvm_map = None
    if rvm_path is not None:
        D = model.foundations.rvm.embed_dim
        rvm_map = np.memmap(rvm_path, dtype=np.float16, mode="r",
                            shape=(T_all, D, H // 64, W // 64))
    cradio_map = moge_map = None
    if foundation_paths is not None:
        moge_map = np.memmap(foundation_paths["moge"], dtype=np.float32,
                             mode="r", shape=tuple(foundation_paths["moge_shape"]))
        if model.stage1.cradio_dim > 0:
            cradio_map = np.memmap(foundation_paths["cradio"], dtype=np.float32,
                                   mode="r", shape=tuple(foundation_paths["cradio_shape"]))

    if hint_k > 0:
        # Windows run out of order: rewind or skip the sequential readers.
        reader = RandomWindowReader(lambda: reader_cls(str(source), meta))
        hint_reader = (RandomWindowReader(
            lambda: make_hint_reader(full_hint_video_path, meta))
            if none_path(full_hint_video_path) is not None else None)
    else:
        reader = reader_cls(str(source), meta)
        hint_reader = make_hint_reader(full_hint_video_path, meta)
    carry_cache = {}
    stage2_frame_cache = {}
    # Last use in execution order, not timeline order: a reference-frame run
    # keeps the pivot overlap while visiting later windows, then walks backward.
    # Only overlap features live on CPU; unique frames never enter the cache.
    feature_last_use = {}
    for step_, i_ in enumerate(order):
        for t_ in range(starts[i_], min(starts[i_] + chunk, T_all)):
            feature_last_use[t_] = step_
    vfm_cache = {}

    def flush_before(t_limit: int):
        ready = []
        for k in sorted(k for k in live_acc if k < t_limit):
            frame = (live_acc.pop(k) / max(live_w.pop(k), 1e-6)).astype(np.float16)
            if on_baton_frames is None:
                baton_fp16[k] = frame
            else:
                model_frame = stage2_frame_cache.pop(k)
                ready.append((k, frame, model_frame))
        if ready:
            on_baton_frames(ready)

    def finalize_frame(t_abs: int):
        frame = (live_acc.pop(t_abs) / max(live_w.pop(t_abs), 1e-6)).astype(np.float16)
        baton_fp16[t_abs] = frame

    try:
        for step, i in enumerate(order):
            t0 = starts[i]
            forward = step < len(starts) - first_hint_window
            t1 = min(t0 + chunk, T_all)
            Tc = t1 - t0
            model_chunk, display_chunk, review_chunk = reader.window(t0, t1)
            hint_cpu = torch.zeros(1, Tc, 1, H, W, dtype=torch.bfloat16)
            hint_quality_cpu = torch.zeros(1, Tc, dtype=torch.bfloat16)
            hint_present = torch.zeros(1, Tc, dtype=torch.bool)
            if hint_reader is not None:
                hint_cpu[0] = hint_reader.window(t0, t1)
                hint_quality_cpu.fill_(float(full_hint_quality))
                hint_present.fill_(True)
            for j, t_abs in enumerate(range(t0, t1)):
                if t_abs in carry_cache:
                    hint_cpu[0, j] = carry_cache[t_abs]
                    hint_quality_cpu[0, j] = float(carry_hint_quality)
                    hint_present[0, j] = True
            if back_cache:
                for j, t_abs in enumerate(range(t0, t1)):
                    if t_abs in back_cache:
                        hint_cpu[0, j] = back_cache[t_abs]
                        hint_quality_cpu[0, j] = float(carry_hint_quality)
                        hint_present[0, j] = True
            if initial_hint is not None and t0 <= hint_k < t1:
                j = hint_k - t0
                hint_cpu[0, j] = initial_hint.to(dtype=hint_cpu.dtype)
                hint_quality_cpu[0, j] = float(initial_hint_quality)
                hint_present[0, j] = True
            if not bool(hint_present.any().item()):
                hint_quality_cpu.fill_(-1.0)

            if on_baton_frames is not None:
                for j, t_abs in enumerate(range(t0, t1)):
                    stage2_frame_cache[t_abs] = model_chunk[j]

            rgb_c = model_chunk.unsqueeze(0).to(device, non_blocking=device.type == "cuda")
            hint_c = hint_cpu.to(device, non_blocking=device.type == "cuda")
            hint_quality_c = hint_quality_cpu.to(device, non_blocking=device.type == "cuda")
            ff = rgb_radio = rgb_moge = None
            if foundation_paths is None:
                missing = [j for j in range(Tc) if t0 + j not in vfm_cache]
                if missing:
                    rgb_found = display_chunk[missing].unsqueeze(0).to(
                        device, non_blocking=device.type == "cuda")
                    rgb_radio, rgb_moge = _build_foundation_inputs(rgb_found)
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        ff = model.foundations(
                            rgb_cradio=rgb_radio.reshape(len(missing), 3, *rgb_radio.shape[-2:]),
                            rgb_moge=rgb_moge.reshape(len(missing), 3, *rgb_moge.shape[-2:]),
                        )
                    del rgb_found, rgb_radio, rgb_moge
                if len(missing) == Tc:
                    cradio_feat, moge_feat = ff["cradio"].unsqueeze(0), ff["moge"].unsqueeze(0)
                else:
                    cached = [j for j in range(Tc) if t0 + j in vfm_cache]
                    features = []
                    for axis, key in enumerate(("cradio", "moge")):
                        reused = torch.stack([vfm_cache[t0 + j][axis] for j in cached]).to(device)
                        full = reused.new_empty((Tc, *reused.shape[1:]))
                        full[cached] = reused
                        if missing:
                            full[missing] = ff[key]
                        features.append(full.unsqueeze(0))
                    cradio_feat, moge_feat = features
                    del features, full, reused
                keep = [(j, t0 + j) for j in range(Tc) if feature_last_use[t0 + j] > step
                        and t0 + j not in vfm_cache]
                if keep:
                    indices = [j for j, _ in keep]
                    c_cpu = cradio_feat[0, indices].cpu()
                    m_cpu = moge_feat[0, indices].cpu()
                    for pos, (_, absolute) in enumerate(keep):
                        # Clone each frame so an expired slice cannot retain a
                        # whole window's storage (especially at the pivot).
                        vfm_cache[absolute] = (c_cpu[pos].clone(), m_cpu[pos].clone())
                    del c_cpu, m_cpu
                for absolute in list(vfm_cache):
                    if feature_last_use[absolute] <= step:
                        del vfm_cache[absolute]

            else:
                moge_feat = torch.from_numpy(np.asarray(moge_map[t0:t1]).copy())
                moge_feat = moge_feat.unsqueeze(0).to(device, non_blocking=device.type == "cuda").float()
                cradio_feat = torch.from_numpy(np.asarray(cradio_map[t0:t1]).copy())
                cradio_feat = cradio_feat.unsqueeze(0).to(device, non_blocking=device.type == "cuda").float()
            rvm_feat = None
            if rvm_map is not None:
                rvm_feat = torch.from_numpy(np.asarray(rvm_map[t0:t1]).copy())
                rvm_feat = rvm_feat.unsqueeze(0).to(device, non_blocking=device.type == "cuda").float()
            next_start = starts[i + 1] if i + 1 < len(starts) else T_all
            forward_start = max(t0, next_start) if forward else t1
            backward_end = (min(starts[i - 1] + chunk, t1)
                            if hint_k > 0 and i <= first_hint_window and i > 0 else t0)
            carry_ranges = []
            if carry_hint_from_aux:
                if forward_start < t1:
                    carry_ranges.append((forward_start, t1))
                if backward_end > t0:
                    carry_ranges.append((t0, backward_end))
            aux_start = min((a for a, _ in carry_ranges), default=t0) - t0
            aux_end = max((b for _, b in carry_ranges), default=t0) - t0
            with torch.autocast(device.type, dtype=torch.bfloat16):
                s1 = model.stage1(
                    rgb_c, hint_c, moge_feat, cradio_feat=cradio_feat,
                    rvm_feat=rvm_feat, t_stride=1.0,
                    hint_quality=hint_quality_c,
                    return_bottleneck=False, aux_alpha_only=True,
                    aux_start=aux_start if carry_ranges else None, aux_end=aux_end,
                )
            baton_gpu = s1["baton"][0].float()
            if carry_ranges:
                aux_alpha = s1["aux"][0, :, 0:1].float()
                aux_full = F.interpolate(
                    aux_alpha, size=(H, W), mode="bilinear",
                    align_corners=False).clamp(0.0, 1.0)
                aux_cpu = aux_full.to("cpu", dtype=torch.bfloat16)
                if forward:
                    for t_abs in range(forward_start, t1):
                        carry_cache[t_abs] = aux_cpu[t_abs - t0 - aux_start].clone()
                    next_start = starts[i + 1] if i + 1 < len(starts) else T_all
                    for old_t in [k for k in carry_cache if k < next_start]:
                        del carry_cache[old_t]
                if hint_k > 0 and i <= first_hint_window and i > 0:
                    # Hints for the previous (earlier) window: the frames it
                    # shares with this one.
                    back_cache.clear()
                    for t_abs in range(t0, min(starts[i - 1] + chunk, T_all)):
                        back_cache[t_abs] = aux_cpu[t_abs - t0 - aux_start].clone()
                del aux_alpha, aux_full, aux_cpu
            elif forward:
                carry_cache.clear()
            w = taper_weights(Tc, overlap, is_first=(i == 0),
                              is_last=(i == len(starts) - 1),
                              device="cpu", dtype=torch.float32)
            weighted = (baton_gpu * w.to(device).view(Tc, 1, 1, 1)).to("cpu").numpy()
            w_np = w.numpy()
            for j, t_abs in enumerate(range(t0, t1)):
                if t_abs not in live_acc:
                    live_acc[t_abs] = weighted[j].copy()
                    live_w[t_abs] = float(w_np[j])
                else:
                    live_acc[t_abs] += weighted[j]
                    live_w[t_abs] += float(w_np[j])
            next_start = starts[i + 1] if i + 1 < len(starts) else T_all
            if hint_k > 0:
                for t_abs in range(t0, t1):
                    pending[t_abs] -= 1
                    if pending[t_abs] == 0:
                        finalize_frame(t_abs)
            del s1, baton_gpu, weighted, ff, cradio_feat, moge_feat, rvm_feat
            del rgb_c, hint_c, hint_quality_c, hint_cpu, hint_quality_cpu
            del model_chunk, display_chunk, review_chunk
            if hint_k == 0:
                flush_before(next_start)
            if device.type == "mps":
                # Release unused Metal buffers between overlapping windows.
                empty_cache(device)
            print(f"      window {i + 1}/{len(starts)} [{t0}:{t1}]", flush=True)
        synchronize(device)
        if hint_k == 0:
            flush_before(T_all + 1)
        elif live_acc:
            raise RuntimeError("stage 1 left unfinished frames in the accumulator")
    finally:
        _close_readers(reader, hint_reader)

    if baton_fp16 is not None:
        baton_fp16.flush()
    del baton_fp16, live_acc, live_w, rvm_map, cradio_map, moge_map
    empty_cache(device)


def _crop_native_torch(x: torch.Tensor, meta: dict) -> torch.Tensor:
    h, w = meta["model_native_hw"]
    pad_l, _, pad_t, _ = meta["pad"]
    return x[..., pad_t:pad_t + h, pad_l:pad_l + w]


def _resize_output_torch(x: torch.Tensor, meta: dict, mode: str = "bilinear") -> torch.Tensor:
    """Upsample a cropped model-resolution NCHW tensor to the native output size."""
    out_hw = tuple(int(v) for v in meta["output_hw"])
    if tuple(int(v) for v in meta["model_native_hw"]) == out_hw:
        return x
    kwargs = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(x, size=out_hw, mode=mode, **kwargs)


def _linear_adjust_inverse_torch(linear: torch.Tensor, meta: dict) -> torch.Tensor:
    gain = float(meta.get("linear_brightness", 1.0))
    contrast = float(meta.get("linear_contrast", 1.0))
    if abs(gain - 1.0) <= 1e-6 and abs(contrast - 1.0) <= 1e-6:
        return linear
    pivot = float(meta.get("linear_contrast_pivot", 0.18))
    return (linear / gain - pivot) / contrast + pivot


def _despill_average_torch(fg: torch.Tensor, strength: float = 0.5) -> torch.Tensor:
    """Historical green/average despill (thin wrapper over corridorkey.despill)."""
    return despill_mod.despill_torch(fg, strength, "green", "average")


def _premultiply_cutout(frames: np.ndarray) -> np.ndarray:
    """Multiply BGRA cutout RGB by alpha in whatever domain the values are in.

    Video arrays are already encoded (sRGB or linear) uint16, so this
    premultiplies the encoded values, as compositors expect for ProRes 4444.
    EXR arrays are scene-linear float, premultiplied in linear light.
    """
    out = np.array(frames, copy=True)
    alpha = frames[..., 3:4]
    if frames.dtype == np.uint16:
        rgb = frames[..., :3].astype(np.float32) * (alpha.astype(np.float32) / 65535.0)
        out[..., :3] = np.rint(rgb).astype(np.uint16)
    else:
        out[..., :3] = frames[..., :3] * alpha
    return out


def _sample_first_frame_rgb(input_path, meta: dict, reader_kind: str):
    """Subsampled model-resolution display RGB (HWC float) of the first frame."""
    iterator = iter_video_frame_chunks if reader_kind == "video" else iter_frame_dir_chunks
    chunks = iterator(str(input_path), meta, chunk_size=1, need_model=False, view="review")
    try:
        item = next(chunks, None)
    finally:
        chunks.close()
    if item is None:
        return None
    frame = _crop_native_torch(item[2][0].float(), meta)
    return frame.permute(1, 2, 0)[::4, ::4].contiguous().numpy()


def resolve_despill_color(color: str, input_path, meta: dict, reader_kind: str,
                          *, sample: bool = True) -> str:
    """Resolve "auto" once per clip from the first processed frame."""
    despill_mod.validate(color, "average")
    if color != "auto":
        return color
    rgb = None
    if sample:
        try:
            rgb = _sample_first_frame_rgb(input_path, meta, reader_kind)
        except Exception as exc:
            print(f"  [WARNING] Could not sample frame for despill colour detection "
                  f"({exc}); assuming green.")
    return despill_mod.resolve_color("auto", rgb)


def _srgb_to_bgr_uint16_cpu(x: torch.Tensor) -> np.ndarray:
    x = x.clamp(0.0, 1.0)
    x = x[:, [2, 1, 0]].permute(0, 2, 3, 1).contiguous().cpu().numpy()
    return (x * 65535.0).astype(np.uint16)


def _srgb_to_bgra_uint16_cpu(rgb: torch.Tensor, alpha: torch.Tensor) -> np.ndarray:
    rgb = rgb.clamp(0.0, 1.0)
    alpha = alpha.clamp(0.0, 1.0)
    bgra = torch.cat([rgb[:, [2, 1, 0]], alpha], dim=1)
    bgra = bgra.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    return (bgra * 65535.0).astype(np.uint16)


def _chw_to_bgr_f32_cpu(x: torch.Tensor) -> np.ndarray:
    return (x[:, [2, 1, 0]].permute(0, 2, 3, 1)
            .contiguous().cpu().numpy().astype(np.float32, copy=False))


def _chw_to_bgra_f32_cpu(rgb: torch.Tensor, alpha: torch.Tensor) -> np.ndarray:
    bgra = torch.cat([rgb[:, [2, 1, 0]], alpha], dim=1)
    return (bgra.permute(0, 2, 3, 1)
            .contiguous().cpu().numpy().astype(np.float32, copy=False))


def _processed_foreground_torch(meta: dict, logits: torch.Tensor) -> torch.Tensor:
    """One signed scene-linear foreground shared by every processed output."""
    model_rgb = _crop_native_torch(logits[:, 1:4].float(), meta)
    linear = _linear_adjust_inverse_torch(cu.asinh_to_linear(model_rgb), meta)
    linear = _resize_output_torch(linear, meta)
    color = meta.get("despill_color", "green")
    if color == "auto":
        color = "green"
    return despill_mod.despill_torch(
        linear, float(meta.get("despill_strength", 0.5)), color,
        meta.get("despill_method", "average"))


def _render_predictions_exr_torch(meta: dict, outputs: set[str],
                                  checker: torch.Tensor,
                                  logits: torch.Tensor) -> dict[str, np.ndarray]:
    """Render a stage-2 batch as unclamped scene-linear float32 NHWC arrays.

    HDR contract: `fg`, `cutout`, and `checker` color stays in decoded linear
    light with no [0, 1] clamp and no quantization, so values above 1.0 (and
    negative values the model may emit) survive into the EXR files. Alpha is a
    matte and stays clamped to [0, 1].
    """
    alpha_model = logits[:, 0:1].float()
    pa_model = _crop_native_torch(alpha_model, meta).clamp(0.0, 1.0)
    pa = _resize_output_torch(pa_model, meta, "bicubic").clamp(0.0, 1.0)
    rendered: dict[str, np.ndarray] = {}
    if "alpha" in outputs:
        rendered["alpha"] = (pa.permute(0, 2, 3, 1)
                             .contiguous().cpu().numpy()
                             .astype(np.float32, copy=False))
    if not (outputs & {"fg", "cutout", "checker"}):
        return rendered

    foreground = _processed_foreground_torch(meta, logits)
    if "fg" in outputs:
        rendered["fg"] = _chw_to_bgr_f32_cpu(foreground)
    if "cutout" in outputs:
        rendered["cutout"] = _chw_to_bgra_f32_cpu(foreground, pa)
    if "checker" in outputs:
        background = checker.to(device=foreground.device, dtype=foreground.dtype).unsqueeze(0)
        composite = foreground * pa + cu.srgb_to_linear(background) * (1.0 - pa)
        rendered["checker"] = _chw_to_bgr_f32_cpu(composite)
    return rendered


def _render_predictions_torch(meta: dict, outputs: set[str],
                              checker: torch.Tensor,
                              logits: torch.Tensor) -> dict[str, np.ndarray]:
    """Render a stage-2 batch on GPU, returning uint16 BGR/BGRA NHWC arrays.

    This removes the previous per-frame numpy HDR decode, sRGB encode,
    composition, channel shuffle, and uint8 conversion hot path.
    """
    alpha_model = logits[:, 0:1].float()
    pa_model = _crop_native_torch(alpha_model, meta).clamp(0.0, 1.0)
    pa = _resize_output_torch(pa_model, meta, "bicubic").clamp(0.0, 1.0)
    rendered: dict[str, np.ndarray] = {}
    if "alpha" in outputs:
        rendered["alpha"] = _srgb_to_bgr_uint16_cpu(pa.expand(-1, 3, -1, -1))
    if not (outputs & {"fg", "cutout", "checker"}):
        return rendered

    # Match the EXR/camera path before applying the video range and transfer.
    foreground = _processed_foreground_torch(meta, logits).clamp(0.0, 1.0)
    encoded = (foreground if meta.get("cutout_linear", False)
               else cu.linear_to_srgb(foreground))
    if "fg" in outputs:
        rendered["fg"] = _srgb_to_bgr_uint16_cpu(encoded)
    if "cutout" in outputs:
        rendered["cutout"] = _srgb_to_bgra_uint16_cpu(encoded, pa)
    if "checker" in outputs:
        background = checker.to(device=foreground.device, dtype=foreground.dtype).unsqueeze(0)
        composite = foreground * pa + cu.srgb_to_linear(background) * (1.0 - pa)
        rendered["checker"] = _srgb_to_bgr_uint16_cpu(cu.linear_to_srgb(composite))
    return rendered


def _replace_rendered_rgb_with_source(rendered: dict[str, np.ndarray],
                                      source_frames: list[np.ndarray]):
    """Preserve native decoded source RGB while keeping inferred alpha straight."""
    source_bgr = np.stack([frame[..., ::-1] for frame in source_frames])
    if "fg" in rendered:
        rendered["fg"] = source_bgr.astype(np.float32, copy=False)
    if "cutout" in rendered:
        alpha = rendered["cutout"][..., 3:4]
        rendered["cutout"] = np.concatenate((source_bgr, alpha), axis=-1).astype(
            np.float32, copy=False)
    return rendered


def _map_rendered_working(rendered: dict[str, np.ndarray], preset: str,
                          mapped_outputs: set[str], checker: torch.Tensor) -> None:
    """Map unclipped scene RGB once; composite checker AFTER picture formation.

    All arrays remain BGR(A) float. Mapping is limited to video outputs;
    EXR arrays always retain their scene or source interpretation.
    Alpha and unmapped camera/source outputs never pass through OpenDRT.
    """
    from .display_mapping import map_scene_to_display_linear
    mapped_cutout = None
    if mapped_outputs & {"cutout", "checker"}:
        cutout = rendered["cutout"]
        mapped_cutout = map_scene_to_display_linear(cutout[..., 2::-1], preset)[..., ::-1]
    if "checker" in mapped_outputs:
        alpha = rendered["cutout"][..., 3:4]
        background = np.ascontiguousarray(checker.permute(1, 2, 0).cpu().numpy()[None, ..., ::-1])
        rendered["checker"] = (mapped_cutout * alpha
                                + cu.srgb_to_linear(background) * (1.0 - alpha))
    if "cutout" in mapped_outputs:
        rendered["cutout"] = np.concatenate((mapped_cutout, rendered["cutout"][..., 3:4]), axis=-1)
    if "fg" in mapped_outputs:
        rendered["fg"] = map_scene_to_display_linear(rendered["fg"][..., ::-1], preset)[..., ::-1]


def _float_output_to_video(frames: np.ndarray, name: str, *,
                           rgb_encoded: bool = False,
                           cutout_linear: bool = False) -> np.ndarray:
    """Quantize one float output at the writer boundary, leaving alpha linear.

    Camera/source RGB is already encoded. Checker composites are always linear
    Rec.709, independently of the foreground policy and its container format.
    """
    if name == "alpha":
        values = np.repeat(frames, 3, axis=-1)
    else:
        rgb = frames[..., :3]
        if name == "checker" or not (rgb_encoded or (name in {"fg", "cutout"} and cutout_linear)):
            rgb = cu.linear_to_srgb(np.maximum(rgb, 0.0))
        values = (np.concatenate((rgb, frames[..., 3:4]), axis=-1)
                  if name == "cutout" else rgb)
    return (np.clip(values, 0.0, 1.0) * 65535.0).astype(np.uint16)


def _write_color_manifest(path: str | os.PathLike, manifest: dict) -> None:
    """Compatibility helper for atomically merging output descriptions."""
    merge_manifest(Path(path), manifest)


def _encode_rendered_camera_source(rendered: dict[str, np.ndarray],
                                   profile_id: str, *, video: bool,
                                   legacy_linear: bool = False):
    """Convert unclamped working-linear render arrays to camera-log output.

    EXR retains signed and over-range camera code values. Video output must
    quantize to its representable range, but its camera primaries/TRC tags are
    intentionally omitted by the writer.
    """
    if profile_id == "legacy" and not legacy_linear:
        encode_rgb = lambda rgb: cu.linear_to_srgb(np.maximum(rgb, 0.0))
    elif profile_id == "legacy":
        encode_rgb = lambda rgb: rgb
    else:
        from .camera_color import encode_from_working
        encode_rgb = lambda rgb: encode_from_working(rgb, profile_id)
    if "fg" in rendered:
        rendered["fg"] = np.ascontiguousarray(
            encode_rgb(rendered["fg"][..., ::-1])[..., ::-1])
    if "cutout" in rendered:
        cutout = rendered["cutout"]
        rgb = encode_rgb(cutout[..., 2::-1])
        rendered["cutout"] = np.concatenate(
            (rgb[..., ::-1], cutout[..., 3:4]), axis=-1)
    if video:
        for name in ("fg", "cutout"):
            if name in rendered:
                rendered[name] = (
                    np.clip(rendered[name], 0.0, 1.0) * 65535.0
                ).astype(np.uint16)
        if "checker" in rendered:
            checker_rgb = rendered["checker"][..., ::-1]
            checker_srgb = np.clip(
                cu.linear_to_srgb(np.maximum(checker_rgb, 0.0)), 0.0, 1.0)
            rendered["checker"] = (
                checker_srgb[..., ::-1] * 65535.0
            ).astype(np.uint16)
        if "alpha" in rendered:
            alpha = np.clip(rendered["alpha"], 0.0, 1.0)
            alpha_rgb = np.repeat(alpha, 3, axis=-1)
            rendered["alpha"] = (alpha_rgb * 65535.0).astype(np.uint16)
    return rendered


def is_out_of_memory(exc: BaseException) -> tuple[bool, str]:
    """(is_oom, device label) for CUDA and Metal allocation failures."""
    cls = getattr(torch, "OutOfMemoryError", None)
    if cls is not None and isinstance(exc, cls):
        return True, "CUDA"
    cuda_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_cls is not None and isinstance(exc, cuda_cls):
        return True, "CUDA"
    if isinstance(exc, RuntimeError) and "MPS backend out of memory" in str(exc):
        return True, "MPS"
    return False, ""


MAX_OOM_RETRIES = 3


def run_inference(model, input_path: str, output_dir: str, cfg: InferenceConfig,
                  writer_cfg: WriterConfig, *, initial_hint_path: str | None,
                  hint_video_path: str | None):
    """Run inference. With cfg.auto_vram an out-of-memory failure restarts the
    clip with a smaller Hann window (then low-VRAM mode), a bounded number of
    times. Each attempt cleans up its own writers, staging and scratch files.
    """
    cfg.validate()
    validate_destination(Path(output_dir), input_path)
    # Half EXR cannot retain adjacent 16-bit source codes. Apply the same
    # fidelity guarantee to CLI/API callers as to the desktop output control.
    # Any cfg copy is made here, before the loop, so the object that
    # apply_auto_vram mutates is the one the retry loop reads.
    if cfg.color_output == "source_rgb" and cfg.exr_dtype != "float":
        cfg = replace(cfg, exr_dtype="float")
    kwargs = {"initial_hint_path": initial_hint_path, "hint_video_path": hint_video_path}
    device = model_device(model)
    attempts = 0
    while True:
        try:
            return _run_inference_once(
                model, input_path, output_dir, cfg, writer_cfg, **kwargs)
        except Exception as exc:
            oom, label = is_out_of_memory(exc)
            # Automatic sizing mutates cfg inside the attempt. The caller's
            # starting profile may be entirely different from the one that failed.
            failed_profile = (cfg.hann_chunk, cfg.low_vram)
            if (not oom or not cfg.auto_vram or attempts >= MAX_OOM_RETRIES
                    or cfg.vram_estimate_gb is None
                    or failed_profile == (1, True)):
                raise
            attempts += 1
            cfg.vram_ceiling_gb = cfg.vram_estimate_gb
            print(f"  [AUTO VRAM] {label} out of memory at hann_chunk={failed_profile[0]}, "
                  f"low_vram={failed_profile[1]}; retrying with a smaller profile "
                  f"(attempt {attempts}/{MAX_OOM_RETRIES}).", flush=True)
        # Past the except block, so the traceback no longer pins GPU tensors.
        gc.collect()
        empty_cache(device)


def _run_inference_once(model, input_path: str, output_dir: str, cfg: InferenceConfig,
                        writer_cfg: WriterConfig, *, initial_hint_path: str | None,
                        hint_video_path: str | None):
    device = model_device(model)
    input_path = str(input_path)
    output_dir = str(output_dir)
    cfg.temp_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    is_dir = os.path.isdir(input_path)
    reader_kind = "frame_dir" if is_dir else "video"
    reader_cls = SequentialFrameDirWindowReader if is_dir else SequentialVideoWindowReader
    if is_dir:
        meta = probe_frame_dir_meta(
            input_path, num_frames=cfg.num_frames,
            shape_quantum=cfg.shape_quantum, fps=cfg.frame_dir_fps,
            exr_linear=cfg.frame_dir_linear, model_scale=cfg.model_scale,
            start_frame=cfg.start_frame)
        if (cfg.input_color_space == "legacy" and not cfg.frame_dir_linear
                and meta["frame_paths"]
                and meta["frame_paths"][0].lower().endswith(".exr")):
            print("  [WARNING] EXR input frames are being treated as "
                  "display-coded and clipped to [0, 1]. For scene-linear HDR "
                  "EXR plates, pass --frame_dir_linear.")
    else:
        decoded_frame_count = None
        if cfg.input_color_space != "legacy" or cfg.color_output == "source_rgb":
            from .media_probe import count_decoded_video_frames
            decoded_frame_count = count_decoded_video_frames(input_path, writer_cfg.ffmpeg_bin)
        meta = probe_video_meta(
            input_path, num_frames=cfg.num_frames,
            shape_quantum=cfg.shape_quantum, native_resolution=True,
            start_mode=cfg.start_mode, seed=cfg.seed,
            model_scale=cfg.model_scale,
            linear_brightness=cfg.linear_brightness,
            linear_contrast=cfg.linear_contrast,
            linear_contrast_pivot=cfg.linear_contrast_pivot,
            decoded_frame_count=decoded_frame_count,
            start_frame_override=cfg.start_frame)
    if cfg.input_range not in ("auto", "full", "legal"):
        raise ValueError(f"unsupported input range {cfg.input_range!r}")
    if cfg.color_output not in ("processed_working", "processed_source", "source_rgb"):
        raise ValueError(f"unsupported color output {cfg.color_output!r}")
    effective_color_output = cfg.color_output
    mapped_outputs = {name for name in cfg.outputs if cfg.maps_output(name)}
    if mapped_outputs:
        # Fail before creating writers if the selected transform is unavailable.
        from .display_mapping import map_scene_to_display_linear
        map_scene_to_display_linear(np.zeros((1, 3), np.float32), cfg.display_mapping)
    if cfg.input_color_space != "legacy":
        from .camera_color import PROFILES
        if cfg.input_color_space not in PROFILES:
            raise ValueError(f"unknown input color space {cfg.input_color_space!r}")
    if (effective_color_output in ("processed_source", "source_rgb") and is_dir
          and cfg.input_color_space == "legacy" and cfg.frame_dir_linear
          and cfg.output_format != "exr" and cfg.outputs & {"fg", "cutout"}):
        raise ValueError(
            "Source RGB output from scene-linear frame sequences requires EXR. "
            "Select processed_working for display-encoded video.")
    meta["input_color_space"] = cfg.input_color_space
    meta["color_output"] = effective_color_output
    meta["input_range"] = cfg.input_range
    meta["ffmpeg_bin"] = writer_cfg.ffmpeg_bin
    if is_dir and cfg.input_color_space != "legacy":
        meta["linear_brightness"] = float(cfg.linear_brightness)
        meta["linear_contrast"] = float(cfg.linear_contrast)
        meta["linear_contrast_pivot"] = float(cfg.linear_contrast_pivot)
    T_all = int(meta["num_frames"])
    H, W = meta["shape_hw"]
    hint_index = 0
    if int(cfg.hint_frame) >= 0:
        if none_path(initial_hint_path) is None:
            raise ValueError("hint_frame needs a first-frame hint matte")
        first_abs = int(meta.get("start_frame", 0))
        hint_index = int(cfg.hint_frame) - first_abs
        if not 0 <= hint_index < T_all:
            raise ValueError(
                f"hint_frame {cfg.hint_frame} is outside the processed range "
                f"{first_abs}-{first_abs + T_all - 1}")
    if cfg.auto_vram:
        apply_auto_vram(cfg, (H, W), T_all, device)
    cfg.validate()
    H_out, W_out = meta["output_hw"]
    meta["cutout_linear"] = cfg.cutout_linear
    meta["despill_strength"] = cfg.despill_strength
    needs_despill = (effective_color_output != "source_rgb"
                     and bool(cfg.outputs & {"fg", "cutout", "checker"}))
    meta["despill_color"] = resolve_despill_color(
        cfg.despill_color, input_path, meta, reader_kind,
        sample=needs_despill and cfg.despill_strength > 0.0)
    meta["despill_method"] = cfg.despill_method
    if needs_despill:
        print(f"  Despill: colour={meta['despill_color']}"
              f"{' (auto)' if cfg.despill_color == 'auto' else ''} "
              f"method={cfg.despill_method} strength={cfg.despill_strength:g}")
    fps = float(meta["native_fps"])
    clip_name = raw_clip_name(input_path)
    checker = make_checker(H_out, W_out)
    checker_t = torch.from_numpy(checker)
    writers = {}
    source_reader = None
    transaction = OutputTransaction(Path(output_dir), input_path, clip_name,
                                    keep_takes=int(getattr(writer_cfg, "keep_takes", 0) or 0))
    render_dir = transaction.stage
    scratch = tempfile.TemporaryDirectory(prefix="inference-", dir=cfg.temp_dir)
    scratch_dir = Path(scratch.name)
    suffix = {
        "alpha": "alpha",
        "fg": "fg",
        "checker": "checker",
        "cutout": "cutout",
    }
    try:
        use_exr = cfg.output_format == "exr"
        output_formats = {name: cfg.format_for(name) for name in cfg.outputs}
        output_extensions = {
            name: ("_exr" if fmt == "exr" else
                   ".mov" if name == "cutout" or fmt == "prores" else ".mp4")
            for name, fmt in output_formats.items()
        }
        for name in sorted(cfg.outputs):
            if name not in suffix:
                raise ValueError(f"unsupported output choice: {name}")
            if output_formats[name] == "exr":
                channels = 4 if name == "cutout" else (1 if name == "alpha" else 3)
                writers[name] = ExrSequenceWriter(
                    str(render_dir / f"{clip_name}_{suffix[name]}_exr"),
                    fps, (W_out, H_out), channels=channels,
                    dtype=cfg.exr_dtype, frame_name=f"{clip_name}_{suffix[name]}",
                    workers=cfg.exr_workers)
            else:
                ext = output_extensions[name]
                channels = 4 if name == "cutout" else 3
                linear_rgb = (name in {"fg", "cutout"} and cfg.cutout_linear
                                 and effective_color_output == "processed_working")
                color_trc = "linear" if name == "alpha" or linear_rgb else "iec61966-2-1"
                writers[name] = ThreadedVideoWriter(
                    str(render_dir / f"{clip_name}_{suffix[name]}{ext}"),
                    fps, (W_out, H_out), writer_cfg, channels=channels,
                    color_trc=color_trc,
                    prores=output_formats[name] == "prores",
                    tag_color=not (
                        cfg.input_color_space != "legacy"
                        and effective_color_output in ("processed_source", "source_rgb")
                        and name in ("fg", "cutout")))

        if (effective_color_output == "source_rgb" and not is_dir
                and cfg.outputs & {"fg", "cutout", "checker"}):
            from .camera_video import CameraVideoReader
            source_reader = CameraVideoReader(
                input_path, width=int(meta["native_hw"][1]),
                height=int(meta["native_hw"][0]),
                input_range=cfg.input_range, ffmpeg_bin=writer_cfg.ffmpeg_bin)

        render_settings = asdict(cfg)
        render_settings["outputs"] = sorted(cfg.outputs)
        render_settings["temp_dir"] = str(cfg.temp_dir)
        # Transient auto-VRAM bookkeeping is not a render setting.
        render_settings.pop("vram_estimate_gb", None)
        render_settings.pop("vram_ceiling_gb", None)
        render_settings.pop("exr_workers", None)
        render_settings.update(
            writer=asdict(writer_cfg), output_width=W_out, output_height=H_out,
            hint_first_frame=str(initial_hint_path) if initial_hint_path else None,
            hint_frame=(int(meta.get("start_frame", 0)) + hint_index
                        if none_path(initial_hint_path) is not None else None),
            hint_video=str(hint_video_path) if hint_video_path else None,
        )
        output_profiles = {}
        source_output_profile = (
            cfg.input_color_space if cfg.input_color_space != "legacy" else
            ("linear_rec709" if is_dir and cfg.frame_dir_linear else "srgb"))
        alpha_mode = "premultiplied" if cfg.cutout_premultiplied else "straight"
        cutout_alpha = {}
        for name in cfg.outputs:
            cutout_alpha = ({"alpha": alpha_mode, "alpha_mode": alpha_mode}
                            if name == "cutout" else {})
            if name == "alpha":
                output_profiles[name] = {"profile": "matte", "data": "matte"}
            elif name == "checker":
                output_profiles[name] = {
                    "profile": "linear_rec709" if output_formats[name] == "exr" else "srgb"}
            elif effective_color_output in ("processed_source", "source_rgb"):
                output_profiles[name] = {
                    "profile": source_output_profile,
                    **cutout_alpha,
                }
            else:
                output_profiles[name] = {
                    "profile": ("linear_rec709" if use_exr else
                                ("linear_rec709" if name in {"fg", "cutout"} and cfg.cutout_linear
                                 else "srgb")),
                    **cutout_alpha,
                }
            extension = output_extensions[name]
            output_profiles[name]["path"] = f"{clip_name}_{suffix[name]}{extension}"
            output_profiles[name]["format"] = output_formats[name]
            output_profiles[name]["native_fps"] = fps
            output_profiles[name]["render_settings"] = render_settings
            output_profiles[name]["display_mapping"] = cfg.display_mapping
            output_profiles[name]["mapping_baked"] = name in mapped_outputs
            scene_rgb = (name != "alpha" and name not in mapped_outputs
                         and (output_profiles[name]["profile"] == "linear_rec709"
                              or (name in {"fg", "cutout"}
                                  and effective_color_output != "processed_working")))
            output_profiles[name]["view_transform"] = (
                cfg.display_mapping if scene_rgb and cfg.display_mapping != "legacy" else True)
            output_profiles[name]["reference"] = (
                "data" if name == "alpha" else "display" if name in mapped_outputs
                else "source" if effective_color_output != "processed_working" and name != "checker"
                else "scene" if output_formats[name] == "exr" else "display")
            output_profiles[name]["start_frame"] = int(meta.get("start_frame", 0))
        color_manifest = {
            "schema_version": 1,
            "native_fps": fps,
            "input_color_space": cfg.input_color_space,
            "color_output": effective_color_output,
            "input_range": cfg.input_range,
            "outputs": output_profiles,
        }
        if needs_despill:
            color_manifest["despill"] = {
                "color": meta["despill_color"],
                "requested_color": cfg.despill_color,
                "method": cfg.despill_method,
                "strength": float(cfg.despill_strength),
                "outputs": sorted(cfg.outputs & {"fg", "cutout", "checker"}),
            }
        if (effective_color_output in ("processed_source", "source_rgb")
                and cfg.outputs & {"fg", "cutout"}
                and not use_exr):
            color_manifest["video_note"] = (
                "Source-encoded RGB was clipped to [0,1] and encoded through a lossy "
                "video codec. Camera-log primaries/TRC tags are omitted; Y'CbCr "
                "matrix metadata is BT.709. Use EXR for unclipped float output.")
        initial_hint = (
            load_initial_hint_frame(initial_hint_path, meta)
            if none_path(initial_hint_path) is not None else None
        )
        _phase1_setup(model, stage1_on_gpu=not cfg.low_vram)
        if cfg.low_vram:
            configure_low_vram_inference(model, cfg)
        rvm_path = scratch_dir / f"{clip_name}_rvm_feat.f16"
        baton_path = scratch_dir / f"{clip_name}_baton.f16"
        foundation_prefix = scratch_dir / f"{clip_name}_foundation"
        for p in (
            rvm_path, baton_path, Path(str(foundation_prefix) + "_cradio.f32"),
            Path(str(foundation_prefix) + "_moge.f32"),
        ):
            safe_remove(p)
        if model.foundations.rvm is not None:
            precompute_rvm_to_memmap(
                model, input_path, meta, rvm_path,
                chunk=max(1, min(int(cfg.hann_chunk), 8)),
                reader_kind=reader_kind)
            model.foundations.rvm.cpu()
            empty_cache(device)
            rvm_feat_path = rvm_path
        else:
            rvm_feat_path = None
        foundation_paths = None
        if cfg.low_vram:
            foundation_paths = precompute_foundations_to_memmap(
                model, input_path, meta, foundation_prefix,
                chunk=max(1, int(cfg.low_vram_foundation_chunk)),
                reader_kind=reader_kind)
            model.foundations.cpu()
            model.stage2.cpu()
            model.stage1.to(device)
            empty_cache(device)
        else:
            # _phase1_setup already placed stage 2 on the device.
            _move_if_needed(model.stage2, device)
            model.stage2.eval()

        stage2_batch = max(1, int(cfg.stage2_batch))

        def original_source_codes(relative_index: int) -> np.ndarray:
            absolute_index = int(meta["start_frame"]) + int(relative_index)
            if is_dir:
                from .camera_video import read_frame_dir_codes
                # frame_paths is already sliced to the selected range.
                return read_frame_dir_codes(meta["frame_paths"][int(relative_index)])
            if source_reader is None:
                raise RuntimeError("source RGB reader was not initialized")
            return source_reader.read_code_frame(absolute_index)

        def apply_color_output(rendered, sub):
            if effective_color_output != "source_rgb":
                if mapped_outputs:
                    _map_rendered_working(rendered, cfg.display_mapping, mapped_outputs, checker_t)
                elif (effective_color_output == "processed_working" and "checker" in rendered
                      and output_formats["checker"] != "exr" and rendered["checker"].dtype != np.uint16):
                    cutout = rendered["cutout"]
                    background = np.ascontiguousarray(checker_t.permute(1, 2, 0).cpu().numpy()[None, ..., ::-1])
                    rendered["checker"] = (np.clip(cutout[..., :3], 0.0, 1.0) * cutout[..., 3:4]
                                           + cu.srgb_to_linear(background) * (1.0 - cutout[..., 3:4]))
                if effective_color_output == "processed_source":
                    return _encode_rendered_camera_source(
                        rendered, cfg.input_color_space, video=False,
                        legacy_linear=is_dir and cfg.frame_dir_linear)
                return rendered

            if cfg.outputs <= {"alpha"}:
                return rendered

            # source_rgb keeps the decoded source codes at native dimensions;
            # only the inferred straight-alpha matte comes from the model.
            source_frames = [original_source_codes(item[0]) for item in sub]
            source_alpha = rendered.get("alpha")
            source_bgr = np.stack([frame[..., ::-1] for frame in source_frames]).astype(
                np.float32, copy=False)
            source_output = {}
            if "alpha" in rendered:
                source_output["alpha"] = rendered["alpha"]
            if "fg" in cfg.outputs:
                source_output["fg"] = source_bgr
            if "cutout" in cfg.outputs and source_alpha is not None:
                source_output["cutout"] = np.concatenate((source_bgr, source_alpha), axis=-1)
            if "checker" in cfg.outputs and source_alpha is not None:
                bg_srgb = checker_t.permute(1, 2, 0).cpu().numpy()[None]
                bg_linear = cu.srgb_to_linear(bg_srgb)
                checker_frames = []
                for source_codes, alpha in zip(source_frames, source_alpha):
                    if cfg.input_color_space == "legacy":
                        source_linear = (source_codes if is_dir and cfg.frame_dir_linear
                                         else cu.srgb_to_linear(source_codes))
                    else:
                        from .camera_color import decode_to_working
                        source_linear = decode_to_working(
                            source_codes, cfg.input_color_space)
                    if "checker" in mapped_outputs:
                        source_linear = map_scene_to_display_linear(source_linear, cfg.display_mapping)
                    comp = source_linear * alpha + bg_linear[0] * (1.0 - alpha)
                    checker_frames.append(comp[..., ::-1])
                source_output["checker"] = np.stack(checker_frames).astype(np.float32)
            return source_output

        def write_prediction_batches(items):
            device = next(model.stage2.parameters()).device
            for offset in range(0, len(items), stage2_batch):
                sub = items[offset:offset + stage2_batch]
                rgb_t = torch.stack([item[2] for item in sub], dim=0)
                rgb_t = rgb_t.unsqueeze(0).to(device, non_blocking=device.type == "cuda")
                baton_np = np.stack([item[1] for item in sub], axis=0)
                baton_t = torch.from_numpy(baton_np).unsqueeze(0)
                baton_t = baton_t.to(device, non_blocking=device.type == "cuda").float()
                with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
                    logits = model.stage2(rgb_t, baton_t)
                    if isinstance(logits, tuple):
                        logits = logits[0]
                if effective_color_output == "source_rgb":
                    # Only infer the matte. RGB comes straight from the
                    # decoded source, so don't run despill or RGB render paths.
                    render_outputs = {"alpha"} if cfg.outputs & {
                        "alpha", "fg", "cutout", "checker"} else set()
                else:
                    render_outputs = set(cfg.outputs)
                    if ("checker" in mapped_outputs or (effective_color_output == "processed_working"
                            and "checker" in cfg.outputs and output_formats["checker"] != "exr")):
                        render_outputs.add("cutout")  # Shared foreground/matte for video checker.
                float_outputs = {
                    name for name in render_outputs
                    if use_exr or effective_color_output != "processed_working" or mapped_outputs
                }
                video_outputs = render_outputs - float_outputs
                rendered = {}
                if float_outputs:
                    rendered.update(_render_predictions_exr_torch(
                        meta, float_outputs, checker_t, logits[0]))
                if video_outputs:
                    rendered.update(_render_predictions_torch(
                        meta, video_outputs, checker_t, logits[0]))
                rendered = apply_color_output(rendered, sub)
                for hidden in set(rendered) - set(cfg.outputs):
                    del rendered[hidden]
                for name, frames in rendered.items():
                    if output_formats[name] != "exr" and frames.dtype != np.uint16:
                        frames = _float_output_to_video(
                            frames, name,
                            rgb_encoded=effective_color_output != "processed_working",
                            cutout_linear=cfg.cutout_linear)
                    if name == "cutout" and cfg.cutout_premultiplied:
                        frames = _premultiply_cutout(frames)
                    writers[name].write_many(frames)
                del logits, baton_t, rgb_t, baton_np, rendered

        hann_stage1_stream(
            model, input_path, meta, reader_cls=reader_cls,
            reader_kind=reader_kind, chunk=cfg.hann_chunk, stride=cfg.hann_stride,
            baton_path=baton_path, initial_hint=initial_hint,
            initial_hint_quality=cfg.hint_quality,
            full_hint_video_path=hint_video_path,
            full_hint_quality=cfg.hint_quality,
            rvm_path=rvm_feat_path, foundation_paths=foundation_paths,
            carry_hint_from_aux=cfg.carry_hint,
            carry_hint_quality=cfg.carry_hint_quality,
            on_baton_frames=(None if cfg.low_vram or hint_index > 0
                             else write_prediction_batches),
            initial_hint_index=hint_index)

        def render_stage2_from_baton():
            print(f"    Stage2 rendering: frames={T_all}", flush=True)
            baton = np.memmap(
                baton_path, dtype=np.float16, mode="r",
                shape=(T_all, model.stage1.d_16, H // 16, W // 16))
            reader = reader_cls(input_path, meta)
            try:
                for t0 in range(0, T_all, stage2_batch):
                    t1 = min(T_all, t0 + stage2_batch)
                    model_chunk, _display_chunk, _review_chunk = reader.window(t0, t1)
                    items = [
                        (t, np.asarray(baton[t]).copy(), model_chunk[t - t0])
                        for t in range(t0, t1)
                    ]
                    write_prediction_batches(items)
                    print(f"      output frames {t1}/{T_all}", flush=True)
                    del model_chunk, _display_chunk, _review_chunk, items
            finally:
                try:
                    _close_readers(reader)
                finally:
                    del baton

        if cfg.low_vram:
            _phase2_setup(model)
        if cfg.low_vram or hint_index > 0:
            render_stage2_from_baton()
        print("    Keying complete; closing outputs", flush=True)
    finally:
        primary_error = sys.exc_info()[1]
        cleanup_errors = []
        if source_reader is not None:
            try:
                source_reader.close()
            except Exception as exc:
                cleanup_errors.append(exc)
        for writer in writers.values():
            try:
                writer.release(abort=primary_error is not None or bool(cleanup_errors))
            except Exception as exc:
                cleanup_errors.append(exc)
        for finalizer in (scratch.cleanup, lambda: empty_cache(device)):
            try:
                finalizer()
            except Exception as exc:
                cleanup_errors.append(exc)
        if primary_error is not None or cleanup_errors:
            try:
                transaction.abort()
            except Exception as exc:
                cleanup_errors.append(exc)
            if primary_error is None:
                raise cleanup_errors[0]
            for exc in cleanup_errors:
                print(f"[WARNING] Cleanup reported: {exc}")
    try:
        for name, writer in writers.items():
            if writer.written_frames != T_all:
                raise RuntimeError(f"Incomplete {name} output: {writer.written_frames}/{T_all} frames")
        published = transaction.commit(color_manifest, T_all)
    except BaseException:
        try:
            transaction.abort()
        except Exception as exc:
            print(f"[WARNING] Staging cleanup reported: {exc}")
        raise
    print(f"  wrote {len(writers)} output(s) for {clip_name} "
          f"({T_all} frames @ {W_out}x{H_out})")
    return OutputSnapshot(
        {name: contained_path(transaction.root, entry["path"])
         for name, entry in published["outputs"].items()}, published)
