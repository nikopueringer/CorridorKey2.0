"""Persistent CUDA/MPS worker for OpenFX. Start with python -m ofx.worker.

One model, one inference at a time. By default OFX requests use independent
single-frame windows, so seeking is deterministic. Protocol v3 requests carry
2..9 neighbouring frames (the plugin's "Temporal context"); they run as one
temporal window and only the centre frame is returned, so each output frame
costs about as many model frames as the window holds. For hints and long
clips use the desktop queue and import its EXR or ProRes 4444 output.

The model runs with despill disabled and the raw straight linear foreground
and alpha are kept in a two-entry LRU keyed by the input pixels, transfer
flag, internal resolution and memory mode. Despill strength, colour and
method are applied to that cached foreground, so moving those controls never
re-runs inference. In normal mode the weights stay resident on the GPU; the
"low GPU memory" request flag restores per-frame offloading.
Set CORRIDORKEY_OFX_SCRATCH to place scratch frames on a faster location.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from collections import OrderedDict
from pathlib import Path
import signal
import socket
import stat
import tempfile
import traceback

from .protocol import (MAX_FRAMES, RESPONSE, RESPONSE_MAGIC, default_socket,
                       disconnected, parse_request, private_directory, read_request_header,
                       receive, send_error, peer_uid, MAX_SOCKET_PATH_BYTES)

HUGE = 65504.0  # largest finite half float; stand-in for +/-Inf from grades
CACHE_SIZE = 2
SCRATCH_ENV = "CORRIDORKEY_OFX_SCRATCH"


class Cancelled(Exception):
    """The host abandoned this frame; drop it and move to the next client."""


def sanitize(pixels):
    """NaN -> 0, +Inf -> 65504, -Inf -> -65504. Returns the input if already finite."""
    import numpy as np
    if np.isfinite(pixels).all():
        return pixels
    return np.nan_to_num(pixels, nan=0.0, posinf=HUGE, neginf=-HUGE)


def frame_config(device, scratch: Path, linear: bool, model_scale: float = 1.0,
                 low_memory: bool = False, window: int = 1):
    """One-window config (one frame, or ``window`` frames for temporal context).
    chunk == stride == frame count gives a single un-overlapped window (the
    runtime's window_starts returns [0] when frames <= chunk) and auto_vram
    stays off so the window is never resized. Despill is always 0 here: it is
    applied afterwards from a cached raw foreground so slider changes never
    re-run the model."""
    from corridorkey.runtime import InferenceConfig
    cfg = InferenceConfig(
        hann_chunk=int(window), hann_stride=int(window), low_vram=bool(low_memory), auto_vram=False,
        carry_hint=False, outputs={"cutout"}, output_format="exr", exr_dtype="float",
        frame_dir_linear=linear, despill_strength=0.0, temp_dir=scratch,
        model_scale=float(model_scale),
    )
    if device.type == "mps":
        # Single-frame requests bypass automatic temporal sizing. Still bound
        # spatial attention allocations for standard PyTorch MPS SDPA.
        cfg.low_vram_foundation_chunk = 1
        cfg.low_vram_swin_window_batch = 1
        cfg.low_vram_mlp_chunk_tokens = 4096
        cfg.low_vram_full_attn_query_chunk_tokens = 128
    return cfg


def scratch_parent() -> str | None:
    value = os.environ.get(SCRATCH_ENV)
    if not value:
        return None
    if not Path(value).is_dir():
        raise RuntimeError(f"{SCRATCH_ENV} is not an existing directory: {value}")
    return value


class FrameKeyer:
    """Caches the raw model output and applies despill/transfer afterwards.

    Subclasses implement ``_infer(pixels, linear, model_scale, low_memory,
    cancelled)`` returning float32 HxWx4: straight scene-linear foreground
    (no despill) with predicted alpha. For temporal requests ``_infer`` is
    additionally called with ``context=`` (list of N sanitized HxWx4 frames,
    time ordered, centre included) and ``centre=`` and returns the centre frame.
    """

    def __init__(self):
        self._cache: OrderedDict = OrderedDict()

    def _infer(self, pixels, linear, model_scale, low_memory, cancelled, context=None, centre=0):
        raise NotImplementedError

    def key(self, pixels, linear: bool, despill: float, cancelled=lambda: False, *,
            model_scale: float = 1.0, low_memory: bool = False,
            color: str = "auto", method: str = "average",
            context=None, centre: int = 0):
        """Key ``pixels``. With ``context`` (N frames, centre included) the
        model sees the whole window; ``pixels`` must be the centre frame."""
        import numpy as np
        from corridorkey import color_utils
        from corridorkey.despill import despill_numpy, resolve_color, validate

        validate(color, method)
        pixels = sanitize(pixels)
        digest = hashlib.sha256(np.ascontiguousarray(pixels, dtype="<f4").data).hexdigest()
        extra = {}
        if context is None:
            digests = (digest,)
        else:
            frames = [sanitize(frame) for frame in context]
            if not 1 <= len(frames) <= MAX_FRAMES or not 0 <= centre < len(frames):
                raise ValueError("Invalid temporal window")
            if any(frame.shape != pixels.shape for frame in frames):
                raise ValueError("Temporal frames must share one size")
            digests = tuple(hashlib.sha256(np.ascontiguousarray(frame, dtype="<f4").data).hexdigest()
                            for frame in frames)
            if digests[centre] != digest:
                raise ValueError("The centre frame must be the keyed frame")
            if len(frames) > 1:
                extra = {"context": frames, "centre": int(centre)}
        # Single-frame keys: (digest,) and centre 0, as a window of one.
        cache_key = (digests, int(centre) if extra else 0, pixels.shape, bool(linear),
                     float(model_scale), bool(low_memory))
        raw = self._cache.get(cache_key)
        if raw is None:
            raw = self._infer(pixels, linear, model_scale, low_memory, cancelled, **extra)
            if raw.shape != pixels.shape:
                raise RuntimeError("Engine returned an invalid frame")
            if not np.isfinite(raw).all():
                raise RuntimeError("Engine returned non-finite pixels")
            self._cache[cache_key] = raw
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(cache_key)
        foreground = raw[:, :, :3]
        if despill > 0:
            # Subsample the plate for screen-colour detection on very large frames.
            step = max(1, int((pixels.shape[0] * pixels.shape[1] / 1e6) ** 0.5))
            resolved = resolve_color(color, pixels[::step, ::step, :3])
            foreground = despill_numpy(foreground, despill, resolved, method)
        result = np.empty(raw.shape, dtype="<f4")
        result[:, :, :3] = foreground if linear else color_utils.linear_to_srgb(foreground)
        result[:, :, 3] = np.clip(raw[:, :, 3], 0, 1) * np.clip(pixels[:, :, 3], 0, 1)
        if not np.isfinite(result).all():
            raise RuntimeError("Engine returned non-finite pixels")
        return result


class Engine(FrameKeyer):
    def __init__(self, root: Path):
        super().__init__()
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from corridorkey.device import select_device, configure_auto_memory
        from corridorkey.runtime import RuntimePaths, load_model

        self.device = select_device()
        configure_auto_memory(self.device)
        self.model = load_model(RuntimePaths.from_package(root), device=str(self.device))
        self.model.requires_grad_(False)
        self._chunking = None  # None, "mps" (bounded attention) or "low"

    def _apply_chunking(self, cfg, low_memory: bool) -> None:
        """Attention/MLP chunking lives in module attributes. Low-memory runs
        let the runtime set it; normal runs keep it only on MPS, and clear it
        again (zero = unbounded) after a low-memory run on other devices."""
        import dataclasses
        from corridorkey.runtime import configure_low_vram_inference
        if low_memory:
            self._chunking = "low"
        elif self.device.type == "mps":
            if self._chunking != "mps":
                configure_low_vram_inference(self.model, cfg)
            self._chunking = "mps"
        elif self._chunking is not None:
            configure_low_vram_inference(self.model, dataclasses.replace(
                cfg, low_vram_enc_frame_chunk=0, low_vram_mlp_chunk_tokens=0,
                low_vram_swin_window_batch=0, low_vram_full_attn_query_chunk_tokens=0))
            self._chunking = None

    def _infer(self, pixels, linear, model_scale, low_memory, cancelled=lambda: False,
               context=None, centre=0):
        import cv2
        import numpy as np
        from corridorkey.device import empty_cache
        from corridorkey.runtime import WriterConfig, run_inference

        # Unique scratch directories prevent collisions with queue jobs or
        # another application. Never read/write a pathname received from a host.
        with tempfile.TemporaryDirectory(prefix="corridorkey-ofx-", dir=scratch_parent()) as scratch:
            root = Path(scratch)
            source = root / "input"
            source.mkdir()
            # Zero-padded names sort in time order, which the runtime relies on.
            frames = list(context) if context is not None else [pixels]
            for index, frame in enumerate(frames):
                name = "frame.exr" if context is None else f"frame_{index:04d}.exr"
                if not cv2.imwrite(str(source / name), frame[:, :, 2::-1]):
                    raise RuntimeError("Could not write the input EXR")
            cfg = frame_config(self.device, root / "scratch", linear, model_scale, low_memory,
                               window=len(frames))
            hooks = []
            def check_cancel(*_):
                if cancelled():
                    raise Cancelled()

            try:
                check_cancel()
                if low_memory:
                    # A preceding frame can leave stage 2 on the GPU. Move both
                    # stages out before foundations are uploaded by the low-VRAM
                    # runtime.
                    self.model.stage1.cpu()
                    self.model.stage2.cpu()
                    empty_cache(self.device)
                # In normal mode the weights stay resident on the device: no
                # CPU round trips and no cache flush between frames.
                self._apply_chunking(cfg, low_memory)
                # Abort at model phase/window boundaries. A running GPU kernel
                # itself cannot be preempted safely by the host's cancellation.
                for module in (self.model.foundations, self.model.foundations.rvm,
                               self.model.stage1, self.model.stage2):
                    if module is not None:
                        hooks.append(module.register_forward_pre_hook(check_cancel))
                outputs = run_inference(
                    self.model, str(source), str(root / "output"), cfg, WriterConfig(),
                    initial_hint_path=None, hint_video_path=None)
                check_cancel()
                # Runtime returns the committed cutout directory. Accept both
                # older bare names and the clip-prefixed sequence filenames.
                files = sorted(path for path in outputs["cutout"].glob("*.exr") if path.is_file())
                if len(files) != len(frames):
                    raise RuntimeError(f"Expected {len(frames)} keyed EXR(s) from the engine, "
                                       f"got {len(files)}")
                result = cv2.imread(str(files[centre if context is not None else 0]),
                                    cv2.IMREAD_UNCHANGED)
                if result is None or result.shape != pixels.shape:
                    raise RuntimeError("Engine returned an invalid frame")
                return np.ascontiguousarray(result[:, :, [2, 1, 0, 3]], dtype="<f4")
            finally:
                for hook in hooks:
                    hook.remove()
                if low_memory:
                    # Low-memory mode must not monopolize unused cached VRAM.
                    empty_cache(self.device)


def serve(path: Path, engine_factory=Engine) -> None:
    import numpy as np

    private_directory(path.parent)
    if len(os.fsencode(path)) > MAX_SOCKET_PATH_BYTES:
        raise ValueError(f"Unix socket path is too long (maximum {MAX_SOCKET_PATH_BYTES} bytes)")
    # Lock lives for the entire server lifetime. A second start cannot unlink
    # the first server's socket. O_NOFOLLOW rejects a substituted lock symlink.
    lock_fd = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lock_fd, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A CorridorKey engine already owns this socket") from None
        engine = engine_factory(Path(__file__).resolve().parents[1])
        if path.exists() or path.is_symlink():
            info = path.lstat()
            if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                raise PermissionError(f"Refusing to replace a non-owned socket: {path}")
            path.unlink()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(path))
            os.chmod(path, 0o600)
            server.listen(4)
            server.settimeout(1)
            running = True

            def stop(*_):
                nonlocal running
                running = False

            previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
            print(f"CK_ENGINE_READY {path}", flush=True)
            try:
                while running:
                    try:
                        conn, _ = server.accept()
                    except socket.timeout:
                        continue
                    with conn:
                        conn.settimeout(30)
                        try:
                            if peer_uid(conn) != os.getuid():
                                raise PermissionError("Only the current user may connect")
                            req = parse_request(read_request_header(conn))
                            size = req.payload_bytes  # one frame
                            frames = [np.frombuffer(receive(conn, size), dtype="<f4").reshape(
                                req.height, req.width, 4) for _ in range(req.frames)]
                            pixels = frames[req.centre]
                            if disconnected(conn):
                                continue
                            temporal = {"context": frames, "centre": req.centre} if req.temporal else {}
                            result = engine.key(
                                pixels, req.linear, req.despill,
                                cancelled=lambda: not running or disconnected(conn),
                                model_scale=req.model_scale, low_memory=req.low_memory,
                                color=req.color, method=req.method, **temporal)
                            payload = np.ascontiguousarray(result, dtype="<f4").tobytes()
                            if len(payload) != size:
                                raise RuntimeError("Invalid engine response size")
                            conn.sendall(RESPONSE.pack(RESPONSE_MAGIC, 0, size) + payload)
                        except Cancelled:
                            print("Cancelled obsolete OFX frame", flush=True)
                        except Exception as exc:
                            traceback.print_exc()
                            try:
                                send_error(conn, exc)
                            except OSError:
                                pass
            finally:
                path.unlink(missing_ok=True)
                for sig, handler in previous.items():
                    signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, default=default_socket())
    args = parser.parse_args()
    serve(args.socket.absolute())


if __name__ == "__main__":
    main()
