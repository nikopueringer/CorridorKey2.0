"""Unix socket lifecycle tests for the persistent OFX worker."""
from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
import shutil
import socket
import struct
import tempfile
import time

import numpy as np
import pytest

from ofx.protocol import (REQUEST_MAGIC_V3, REQUEST_V3, LINEAR, REQUEST_MAGIC_V1, REQUEST_MAGIC_V2, REQUEST_V1, REQUEST_V2,
                          RESPONSE, RESPONSE_MAGIC, receive)
from ofx.worker import FrameKeyer, sanitize, serve


class FakeEngine:
    """Tiny deterministic engine; marker 1 blocks until its release file exists."""

    def __init__(self, root: Path, calls: str, release: str, started: str):
        self.calls = Path(calls)
        self.release = Path(release)
        self.started = Path(started)

    def key(self, pixels, linear: bool, despill: float, cancelled=lambda: False, *,
            model_scale=1.0, low_memory=False, color="auto", method="average",
            context=None, centre=0):
        marker = int(pixels[0, 0, 0])
        extra = "" if context is None else (
            ",ctx=" + "/".join(str(int(f[0, 0, 0])) for f in context) + f",centre={centre}")
        with self.calls.open("a") as stream:
            stream.write(f"{marker},{int(linear)},{despill},{model_scale},{int(low_memory)},"
                         f"{color},{method}{extra}\n")
            stream.flush()
            os.fsync(stream.fileno())
        if marker == 1:
            self.started.touch()
            deadline = time.monotonic() + 8
            while not self.release.exists() and time.monotonic() < deadline:
                if cancelled():
                    raise RuntimeError("unexpected cancellation")
                time.sleep(0.01)
        return np.array(pixels, copy=True)


class FakeFactory:
    def __init__(self, calls: str, release: str, started: str):
        self.args = calls, release, started

    def __call__(self, root):
        return FakeEngine(root, *self.args)


@pytest.fixture
def worker(tmp_path):
    # Keep AF_UNIX names below Darwin's 104-byte and Linux's 108-byte limits.
    run_dir = Path(tempfile.mkdtemp(prefix="ckw-", dir="/tmp"))
    sock_path = run_dir / "e.sock"
    calls = run_dir / "calls"
    release = run_dir / "release"
    started = run_dir / "started"
    proc = multiprocessing.get_context("spawn").Process(
        target=serve,
        args=(sock_path,),
        kwargs={"engine_factory": FakeFactory(str(calls), str(release), str(started))},
    )
    proc.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not sock_path.exists() and proc.is_alive():
        time.sleep(0.01)
    assert sock_path.exists(), "worker failed to create its Unix socket"
    try:
        yield sock_path, calls, release, started, proc
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(3)
        if proc.is_alive():
            proc.kill()
            proc.join(3)
        shutil.rmtree(run_dir, ignore_errors=True)


def connect(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(3)
    sock.connect(str(path))
    return sock


def send_request(sock, marker=2, *, header=None, linear=True, v1=False, **fields):
    pixels = np.full((1, 1, 4), marker, dtype="<f4")
    if header is None and v1:
        header = REQUEST_V1.pack(REQUEST_MAGIC_V1, 1, 1, 4, LINEAR if linear else 0,
                                 0.25, pixels.nbytes)
    elif header is None:
        flags = (LINEAR if linear else 0) | fields.pop("extra_flags", 0)
        header = REQUEST_V2.pack(REQUEST_MAGIC_V2, 1, 1, 4, flags, 0.25, pixels.nbytes,
                                 fields.pop("scale", 1.0), fields.pop("color", 0),
                                 fields.pop("method", 0))
    sock.sendall(header + pixels.tobytes())
    return pixels


def get_response(sock):
    magic, status, size = RESPONSE.unpack(receive(sock, RESPONSE.size))
    payload = receive(sock, size)
    assert magic == RESPONSE_MAGIC
    if status:
        return status, payload.decode("utf-8", "replace")
    return status, np.frombuffer(payload, dtype="<f4").reshape(1, 1, 4)


def wait_for(path, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.01)
    assert path.exists(), f"timed out waiting for {path.name}"


def test_complete_queued_request_is_discarded_after_client_closes(worker):
    path, calls, release, started, proc = worker
    first = connect(path)
    first_pixels = send_request(first, 1)
    wait_for(started)

    abandoned = connect(path)
    send_request(abandoned, 2)
    abandoned.close()
    release.touch()

    status, result = get_response(first)
    first.close()
    assert status == 0
    np.testing.assert_array_equal(result, first_pixels)
    # A later sentinel proves the server accepted/handled the abandoned request.
    sentinel = connect(path)
    sentinel_pixels = send_request(sentinel, 3)
    status, result = get_response(sentinel)
    sentinel.close()
    assert status == 0
    np.testing.assert_array_equal(result, sentinel_pixels)
    assert calls.read_text().splitlines() == ["1,1,0.25,1.0,0,auto,average", "3,1,0.25,1.0,0,auto,average"]
    assert proc.is_alive()


def test_bad_request_does_not_stop_server_and_valid_request_succeeds(worker):
    path, calls, release, started, proc = worker
    bad = connect(path)
    invalid = REQUEST_V2.pack(REQUEST_MAGIC_V2, 1, 1, 4, 4, 0.25, 16, 1.0, 0, 0)
    bad.sendall(invalid)
    status, message = get_response(bad)
    bad.close()
    assert status == 1
    assert "Unsupported" in message

    valid = connect(path)
    pixels = send_request(valid, 7, linear=False)
    status, result = get_response(valid)
    valid.close()
    assert status == 0
    np.testing.assert_array_equal(result, pixels)
    assert calls.read_text().splitlines() == ["7,0,0.25,1.0,0,auto,average"]
    assert proc.is_alive()


def test_second_worker_cannot_unlink_or_disrupt_first(worker):
    path, calls, release, started, proc = worker
    second = multiprocessing.get_context("spawn").Process(
        target=serve,
        args=(path,),
        kwargs={"engine_factory": FakeFactory(str(calls), str(release), str(started))},
    )
    second.start()
    second.join(3)
    if second.is_alive():
        second.terminate()
        second.join(2)
        pytest.fail("second worker did not reject the held socket lock")
    assert second.exitcode != 0
    assert path.exists()

    valid = connect(path)
    pixels = send_request(valid, 9)
    status, result = get_response(valid)
    valid.close()
    assert status == 0
    np.testing.assert_array_equal(result, pixels)
    assert calls.read_text().splitlines() == ["9,1,0.25,1.0,0,auto,average"]
    assert proc.is_alive()


def test_v1_and_v2_requests_reach_engine_with_expected_options(worker):
    path, calls, release, started, proc = worker
    for kwargs in ({"v1": True},
                   {"extra_flags": 2, "scale": 0.5, "color": 2, "method": 1}):
        sock = connect(path)
        pixels = send_request(sock, 5, **kwargs)
        status, result = get_response(sock)
        sock.close()
        assert status == 0
        np.testing.assert_array_equal(result, pixels)
    assert calls.read_text().splitlines() == ["5,1,0.25,1.0,1,green,average",
                                              "5,1,0.25,0.5,1,blue,max"]
    bad = connect(path)
    send_request(bad, 5, scale=0.1)
    status, message = get_response(bad)
    bad.close()
    assert status == 1 and "resolution" in message
    assert proc.is_alive()


def test_v3_request_delivers_all_frames_and_centre_to_engine(worker):
    path, calls, release, started, proc = worker
    frames = [np.full((1, 1, 4), m, dtype="<f4") for m in (4, 5, 6)]
    sock = connect(path)
    sock.sendall(REQUEST_V3.pack(REQUEST_MAGIC_V3, 1, 1, 4, LINEAR, 0.25, 16, 1.0, 0, 0, 3, 1)
                 + b"".join(f.tobytes() for f in frames))
    status, result = get_response(sock)
    sock.close()
    assert status == 0
    np.testing.assert_array_equal(result, frames[1])  # centre frame only
    assert calls.read_text().splitlines() == ["5,1,0.25,1.0,0,auto,average,ctx=4/5/6,centre=1"]
    # An oversize window is rejected with a clear error and the worker survives.
    bad = connect(path)
    bad.sendall(REQUEST_V3.pack(REQUEST_MAGIC_V3, 8192, 8192, 4, 0, 0.25, 2 ** 30, 1.0, 0, 0, 3, 1))
    status, message = get_response(bad)
    bad.close()
    assert status == 1 and "total pixels" in message
    assert proc.is_alive()


class CountingKeyer(FrameKeyer):
    """Fake model: counts inference calls; fg = 1.2 * (0.2, 0.8, 0.1), alpha 0.6."""

    def __init__(self):
        super().__init__()
        self.inferences = 0
        self.windows = []

    def _infer(self, pixels, linear, model_scale, low_memory, cancelled, context=None, centre=0):
        self.inferences += 1
        self.windows.append((None if context is None else [float(f[0, 0, 0]) for f in context], centre))
        out = np.empty(pixels.shape, dtype="<f4")
        out[:, :, :3] = np.array([0.2, 0.8, 0.1], dtype="<f4")
        out[:, :, 3] = 0.6
        return out


def make_pixels(seed=0, blue_screen=False):
    rng = np.random.default_rng(seed)
    pixels = rng.random((6, 8, 4), dtype=np.float32)
    pixels[:, :, 3] = 0.5
    if blue_screen:
        pixels[:, :, 2] += 2.0
    return pixels


def test_despill_changes_do_not_rerun_inference():
    keyer = CountingKeyer()
    pixels = make_pixels()
    first = keyer.key(pixels, True, 0.5, color="green", method="average")
    assert keyer.inferences == 1
    for despill, color, method in [(0.9, "green", "average"), (0.5, "blue", "average"),
                                   (0.5, "green", "max"), (0.5, "green", "min"),
                                   (0.0, "auto", "average"), (1.0, "auto", "min")]:
        keyer.key(pixels, True, despill, color=color, method=method)
    assert keyer.inferences == 1
    again = keyer.key(pixels, True, 0.5, color="green", method="average")
    np.testing.assert_array_equal(first, again)
    strong = keyer.key(pixels, True, 1.0, color="green", method="min")
    assert strong[0, 0, 1] < first[0, 0, 1]  # more spill removed
    assert keyer.key(pixels, True, 0.0)[0, 0, 1] == pytest.approx(0.8)


def test_scale_linear_memory_and_pixels_rerun_inference():
    keyer = CountingKeyer()
    pixels = make_pixels()
    keyer.key(pixels, True, 0.5)
    for kwargs in ({"linear": False}, {"model_scale": 0.5}, {"low_memory": True}):
        before = keyer.inferences
        args = {"linear": True, **kwargs}
        keyer.key(pixels, args.pop("linear"), 0.5, **args)
        assert keyer.inferences == before + 1
    before = keyer.inferences
    changed = pixels.copy()
    changed[0, 0, 0] += 0.01
    keyer.key(changed, True, 0.5)
    assert keyer.inferences == before + 1


def test_cache_is_a_two_entry_lru():
    keyer = CountingKeyer()
    a, b, c = make_pixels(1), make_pixels(2), make_pixels(3)
    for p in (a, b):
        keyer.key(p, True, 0.5)
    assert keyer.inferences == 2
    keyer.key(a, True, 0.5)          # refresh a; b is now oldest
    keyer.key(c, True, 0.5)          # evicts b
    assert keyer.inferences == 3
    keyer.key(a, True, 0.5)
    assert keyer.inferences == 3
    keyer.key(b, True, 0.5)
    assert keyer.inferences == 4


def test_default_despill_matches_runtime_average_green():
    import torch
    from corridorkey.runtime import _despill_average_torch
    keyer = CountingKeyer()
    pixels = make_pixels()
    result = keyer.key(pixels, True, 0.37, color="green", method="average")
    fg = torch.from_numpy(np.broadcast_to(np.array([0.2, 0.8, 0.1], dtype="float32"),
                                          (1, 6, 8, 3)).copy()).permute(0, 3, 1, 2)
    expected = _despill_average_torch(fg, strength=0.37)[0].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(result[:, :, :3], expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(result[:, :, 3], 0.6 * 0.5, rtol=1e-6)


def test_auto_colour_uses_input_and_srgb_conversion_follows_despill():
    from corridorkey import color_utils
    keyer = CountingKeyer()
    green_plate = make_pixels()
    green_plate[:, :, 1] += 2.0
    blue_plate = make_pixels(blue_screen=True)
    linear = keyer.key(green_plate, True, 1.0, color="auto")
    forced = keyer.key(green_plate, True, 1.0, color="green")
    np.testing.assert_array_equal(linear, forced)
    blue_auto = keyer.key(blue_plate, True, 1.0, color="auto")
    blue_forced = keyer.key(blue_plate, True, 1.0, color="blue")
    np.testing.assert_array_equal(blue_auto, blue_forced)
    assert not np.array_equal(blue_auto[:, :, :3], keyer.key(blue_plate, True, 1.0, color="green")[:, :, :3])
    srgb = keyer.key(green_plate, False, 1.0, color="green")
    np.testing.assert_allclose(srgb[:, :, :3], color_utils.linear_to_srgb(linear[:, :, :3]), rtol=1e-6)


def test_non_finite_input_is_sanitized_not_rejected():
    seen = []

    class Spy(CountingKeyer):
        def _infer(self, pixels, *args):
            seen.append(np.array(pixels))
            return super()._infer(pixels, *args)

    pixels = make_pixels()
    pixels[0, 0] = [np.nan, np.inf, -np.inf, 0.5]
    result = Spy().key(pixels, True, 0.5)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(seen[0][0, 0], [0.0, 65504.0, -65504.0, 0.5])
    assert sanitize(np.array([1.0], dtype="f4")).tolist() == [1.0]


def test_non_finite_engine_output_is_still_an_error():
    class Bad(CountingKeyer):
        def _infer(self, pixels, *args):
            out = super()._infer(pixels, *args)
            out[0, 0, 0] = np.nan
            return out

    with pytest.raises(RuntimeError, match="non-finite"):
        Bad().key(make_pixels(), True, 0.5)


def test_scratch_override(tmp_path, monkeypatch):
    from ofx.worker import scratch_parent
    monkeypatch.delenv("CORRIDORKEY_OFX_SCRATCH", raising=False)
    assert scratch_parent() is None
    monkeypatch.setenv("CORRIDORKEY_OFX_SCRATCH", str(tmp_path))
    assert scratch_parent() == str(tmp_path)
    monkeypatch.setenv("CORRIDORKEY_OFX_SCRATCH", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError):
        scratch_parent()


def window(*values, size=(6, 8)):
    frames = []
    for v in values:
        f = make_pixels(1)
        f[0, 0, 0] = v
        frames.append(f)
    return frames


def test_temporal_key_passes_all_frames_and_centre_to_infer():
    keyer = CountingKeyer()
    frames = window(0.1, 0.2, 0.3)
    keyer.key(frames[1], True, 0.5, context=frames, centre=1)
    assert keyer.windows == [([pytest.approx(0.1), pytest.approx(0.2), pytest.approx(0.3)], 1)]
    # Single-frame calls never receive context.
    keyer.key(make_pixels(5), True, 0.5)
    assert keyer.windows[-1] == (None, 0)


def test_temporal_cache_key_covers_every_frame_centre_and_params():
    keyer = CountingKeyer()
    a, b, c = window(0.1, 0.2, 0.3)
    keyer.key(b, True, 0.5, context=[a, b, c], centre=1)
    keyer.key(b, True, 0.9, context=[a, b, c], centre=1, color="blue")  # despill only: cached
    assert keyer.inferences == 1
    keyer.key(b, True, 0.5, context=[a, b, c], centre=1)
    assert keyer.inferences == 1
    c2 = c.copy()
    c2[1, 1, 1] += 0.01
    keyer.key(b, True, 0.5, context=[a, b, c2], centre=1)            # neighbour changed
    assert keyer.inferences == 2
    keyer.key(b, True, 0.5, context=[a, b], centre=1)                # window size changed
    assert keyer.inferences == 3
    keyer.key(b, True, 0.5, context=[b, c], centre=0)                # centre index changed
    assert keyer.inferences == 4
    keyer.key(b, False, 0.5, context=[a, b, c], centre=1)            # transfer
    keyer.key(b, True, 0.5, context=[a, b, c], centre=1, model_scale=0.5)
    keyer.key(b, True, 0.5, context=[a, b, c], centre=1, low_memory=True)
    assert keyer.inferences == 7
    keyer.key(b, True, 0.5)                                          # single frame is distinct
    assert keyer.inferences == 8


def test_temporal_context_is_sanitized_and_validated():
    seen = []

    class Spy(CountingKeyer):
        def _infer(self, pixels, *args, **kw):
            seen.append([np.array(f) for f in kw["context"]])
            return super()._infer(pixels, *args, **kw)

    a, b, c = window(0.1, 0.2, 0.3)
    a[0, 0] = [np.nan, np.inf, -np.inf, 0.5]
    assert np.isfinite(Spy().key(b, True, 0.5, context=[a, b, c], centre=1)).all()
    np.testing.assert_array_equal(seen[0][0][0, 0], [0.0, 65504.0, -65504.0, 0.5])
    keyer = CountingKeyer()
    with pytest.raises(ValueError):
        keyer.key(b, True, 0.5, context=[a, b], centre=2)
    with pytest.raises(ValueError):
        keyer.key(b, True, 0.5, context=[a, c], centre=0)  # centre is not the keyed frame
    with pytest.raises(ValueError):
        keyer.key(b, True, 0.5, context=[a, b[:3]], centre=0)
    with pytest.raises(ValueError):
        keyer.key(b, True, 0.5, context=[b] * 10, centre=0)
    assert keyer.inferences == 0
