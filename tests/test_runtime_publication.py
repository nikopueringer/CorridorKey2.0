from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import torch
from torch import nn

import corridorkey.runtime as runtime
from corridorkey.outputs import GENERATIONS_DIR, OutputSnapshot, read_outputs
from corridorkey.video_io import WriterConfig


class _Stage2(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, rgb, _baton):
        b, t, _, h, w = rgb.shape
        return torch.zeros((b, t, 4, h, w), device=rgb.device) + self.anchor


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self._runtime_device = torch.device("cpu")
        self.foundations = nn.Module()
        self.foundations.rvm = None
        self.stage1 = nn.Module()
        self.stage2 = _Stage2()


def _make_source(path: Path, count=2):
    path.mkdir(parents=True)
    for index in range(count):
        rgb = np.full((16, 16, 3), 64 + 64 * index, np.uint8)
        assert cv2.imwrite(str(path / f"frame_{index:04d}.png"), rgb)
    return path


def _fake_hann(_model, _source, meta, *, on_baton_frames, **_kwargs):
    if on_baton_frames is None:
        return
    h, w = meta["shape_hw"]
    d16 = h // 16
    items = [
        (index, np.zeros((1, d16, w // 16), np.float16),
         torch.zeros((3, h, w), dtype=torch.bfloat16))
        for index in range(meta["num_frames"])
    ]
    on_baton_frames(items)


def _fake_render(meta, outputs, _checker, logits):
    t = logits.shape[0]
    h, w = meta["output_hw"]
    result = {}
    for name in sorted(outputs):
        if name == "alpha":
            result[name] = np.full((t, h, w, 1), 0.625, np.float32)
        elif name == "fg":
            result[name] = np.full((t, h, w, 3), 0.25, np.float32)
        elif name == "cutout":
            result[name] = np.full((t, h, w, 4), 0.5, np.float32)
        elif name == "checker":
            result[name] = np.full((t, h, w, 3), 0.75, np.float32)
    return result


def _config(tmp_path, outputs=("alpha", "fg")):
    return runtime.InferenceConfig(
        hann_chunk=1,
        hann_stride=1,
        shape_quantum=1,
        outputs=set(outputs),
        output_format="exr",
        exr_dtype="float",
        frame_dir_fps=25,
        temp_dir=tmp_path / "temp",
    )


def _install_fake_pipeline(monkeypatch):
    monkeypatch.setattr(runtime, "hann_stage1_stream", _fake_hann)
    monkeypatch.setattr(runtime, "_render_predictions_exr_torch", _fake_render)


def _run(model, source, output, cfg):
    return runtime.run_inference(
        model, str(source), str(output), cfg, WriterConfig(),
        initial_hint_path=None, hint_video_path=None,
    )


def test_run_inference_commits_real_exr_outputs_and_returns_flat_paths(
    monkeypatch, tmp_path
):
    _install_fake_pipeline(monkeypatch)
    source = _make_source(tmp_path / "source")
    output = tmp_path / "output"
    snapshot = _run(_Model(), source, output, _config(tmp_path))

    assert isinstance(snapshot, OutputSnapshot)
    assert set(snapshot) == {"alpha", "fg"}
    assert snapshot.metadata["schema_version"] == 3
    assert snapshot.metadata["outputs"]["alpha"]["frame_count"] == 2
    for name, directory in snapshot.items():
        assert directory.is_dir()
        frames = sorted(directory.glob("*.exr"))
        assert len(frames) == 2
        pixels = cv2.imread(str(frames[0]), cv2.IMREAD_UNCHANGED)
        assert pixels is not None
        assert pixels.dtype == np.float32
        expected_shape = (16, 16) if name == "alpha" else (16, 16, 3)
        assert tuple(pixels.shape) == expected_shape
        expected_value = 0.625 if name == "alpha" else 0.25
        np.testing.assert_allclose(pixels, expected_value, atol=1e-6)
    assert snapshot["alpha"].parent == output
    assert not snapshot["alpha"].is_symlink()
    assert not (output / GENERATIONS_DIR).exists()
    assert not list(output.rglob("*.txt"))
    settings = snapshot.entries["fg"]["render_settings"]
    assert settings["outputs"] == ["alpha", "fg"]
    assert settings["despill_strength"] == .5
    assert settings["output_width"] == 16
    assert (output / "source_fg_exr").is_dir()
    assert read_outputs(output, source, "source") == snapshot


@pytest.mark.parametrize(("source_folder", "clip_name"), [
    ("A013_05142203_C092", "A013_05142203_C092"),
    ("Camera take.01/Input", "Camera take.01"),
])
def test_every_exr_output_frame_keeps_clip_name(monkeypatch, tmp_path, source_folder, clip_name):
    _install_fake_pipeline(monkeypatch)
    source = _make_source(tmp_path / source_folder)
    output = tmp_path / "output"
    cfg = _config(tmp_path, outputs=("alpha", "fg", "cutout", "checker"))
    cfg.preview_format = "match"
    snapshot = _run(_Model(), source, output, cfg)

    for name, directory in snapshot.items():
        assert directory.name == f"{clip_name}_{name}_exr"
        assert sorted(path.name for path in directory.iterdir()) == [
            f"{clip_name}_{name}_{index:06d}.exr" for index in range(2)]
        assert snapshot.entries[name]["path"] == directory.name
    assert (output / f"{clip_name}_color.json").is_file()
    assert read_outputs(output, source, clip_name) == snapshot


@pytest.mark.parametrize("output_format", ["video", "prores", "exr"])
@pytest.mark.parametrize("color_output", ["processed_working", "processed_source", "source_rgb"])
def test_independent_mp4_preview_and_master_formats(monkeypatch, tmp_path, output_format, color_output):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is required")
    _install_fake_pipeline(monkeypatch)

    def fake_video_render(meta, outputs, checker, logits):
        return {name: runtime._float_output_to_video(frames, name)
                for name, frames in _fake_render(meta, outputs, checker, logits).items()}

    monkeypatch.setattr(runtime, "_render_predictions_torch", fake_video_render)
    source = _make_source(tmp_path / "source")
    cfg = _config(tmp_path, outputs=("alpha", "fg", "cutout", "checker"))
    cfg.output_format = output_format
    cfg.preview_format = "video"
    cfg.color_output = color_output
    cfg.input_color_space = "sony_slog3_sgamut3_cine"
    cfg.cutout_linear = True  # Must not mislabel camera-log/source cutouts as linear.
    cfg.exr_dtype = "half"  # Original RGB EXR still upgrades to float precision.
    snapshot = _run(_Model(), source, tmp_path / "out", cfg)
    assert snapshot["checker"].name == "source_checker.mp4"
    assert snapshot.entries["checker"]["profile"] == "srgb"
    for name, path in snapshot.items():
        entry = snapshot.entries[name]
        assert path.name.startswith(f"source_{name}")
        assert entry["frame_count"] == 2
        assert entry["native_fps"] == 25
        if output_format == "exr" and name != "checker":
            assert path.is_dir()
            pixels = cv2.imread(str(sorted(path.glob("*.exr"))[0]), cv2.IMREAD_UNCHANGED)
            if color_output == "source_rgb" and name in ("fg", "cutout"):
                np.testing.assert_array_equal(pixels[..., :3], np.float32(64 / 255))
            continue
        stream = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
            "-of", "json", str(path),
        ]))["streams"][0]
        is_prores = name == "cutout" or (output_format == "prores" and name != "checker")
        assert path.suffix == (".mov" if is_prores else ".mp4")
        assert stream["codec_name"] == ("prores" if is_prores else "h264")
        assert int(stream["nb_frames"]) == 2
        if is_prores:
            assert stream["profile"] == "4444"
        if name == "cutout":
            assert stream["pix_fmt"].startswith("yuva444")
            decoded = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
                "-f", "rawvideo", "-pix_fmt", "rgba64le", "pipe:1",
            ])
            rgba = np.frombuffer(decoded, dtype="<u2").reshape(16, 16, 4) / 65535
            expected_alpha = .625 if color_output == "source_rgb" else .5
            np.testing.assert_allclose(rgba[..., 3], expected_alpha, atol=.002)
            if color_output == "source_rgb":
                np.testing.assert_allclose(rgba[..., :3], 64 / 255, atol=.005)
            if color_output != "processed_working":
                assert stream.get("color_transfer", "unknown") in ("unknown", "unspecified")
        if name == "alpha":
            assert stream["color_transfer"] == "linear"
    assert read_outputs(tmp_path / "out", source, "source") == snapshot


def test_source_rgb_checker_only_video_uses_hidden_matte(monkeypatch, tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required")
    _install_fake_pipeline(monkeypatch)
    source = _make_source(tmp_path / "source")
    cfg = _config(tmp_path, outputs=("checker",))
    cfg.preview_format = "video"
    cfg.color_output = "source_rgb"
    snapshot = _run(_Model(), source, tmp_path / "out", cfg)
    assert set(snapshot) == {"checker"}
    assert snapshot["checker"].name == "source_checker.mp4"
    assert snapshot.entries["checker"]["frame_count"] == 2


def test_subset_rerender_retains_settings_of_each_completed_output(monkeypatch, tmp_path):
    _install_fake_pipeline(monkeypatch)
    source = _make_source(tmp_path / "source")
    root = tmp_path / "out"
    cfg = _config(tmp_path, outputs=("cutout",))
    cfg.despill_strength = .25
    _run(_Model(), source, root, cfg)
    cfg.outputs = {"alpha"}
    cfg.despill_strength = .75
    _run(_Model(), source, root, cfg)
    outputs = read_outputs(root, source, "source")
    assert outputs.entries["cutout"]["render_settings"]["despill_strength"] == .25
    assert outputs.entries["alpha"]["render_settings"]["despill_strength"] == .75


def _install_source_rgb_pipeline(monkeypatch):
    """CPU-only inference substitute; exercise actual source readers and writers."""
    monkeypatch.setattr(runtime, "hann_stage1_stream", _fake_hann)

    def render(meta, outputs, checker, logits):
        rendered = _fake_render(meta, outputs, checker, logits)
        h, w = meta["output_hw"]
        alpha = np.broadcast_to(np.linspace(0, 1, w, dtype=np.float32), (h, w))
        if "cutout" in rendered:
            rendered["cutout"][..., :3] = (-10., 42., 3.)  # Must be fully replaced.
            rendered["cutout"][..., 3] = alpha
        if "alpha" in rendered:
            rendered["alpha"][..., 0] = alpha
        return rendered

    monkeypatch.setattr(runtime, "_render_predictions_exr_torch", render)


@pytest.mark.parametrize("profile", ["legacy", "sony_slog3_sgamut3_cine", "arri_logc4_awg4"])
@pytest.mark.parametrize("output_format", ["exr", "prores"])
def test_original_rgb_video_middle_segment_is_native_and_frame_aligned(
    monkeypatch, tmp_path, profile, output_format
):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required")
    _install_source_rgb_pipeline(monkeypatch)
    # Adjacent 16-bit codes, different channel values, unique per-frame content.
    codes = np.empty((6, 16, 32, 3), dtype=np.uint16)
    for index in range(6):
        codes[index] = np.array([10000, 23000, 41000]) + np.arange(32)[:, None] + 2048 * index
    source = tmp_path / "plate.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le",
        "-s:v", "32x16", "-r", "50", "-i", "pipe:0", "-c:v", "ffv1",
        "-level", "3", "-pix_fmt", "gbrp16le", str(source),
    ], input=codes.astype("<u2").tobytes(), check=True)
    cfg = _config(tmp_path, outputs=("fg", "cutout", "alpha"))
    cfg.color_output = "source_rgb"
    cfg.input_color_space = profile
    cfg.input_range = "full"
    cfg.output_format = output_format
    cfg.exr_dtype = "half"  # Runtime must choose float for original RGB EXR.
    cfg.num_frames = 2
    cfg.start_mode = "middle"
    cfg.model_scale = .5
    cfg.shape_quantum = 16
    cfg.despill_strength = 1
    cfg.linear_brightness = 1.75
    cfg.linear_contrast = 1.3
    cfg.stage2_batch = 2
    snapshot = _run(_Model(), source, tmp_path / "out", cfg)
    expected_rgb = codes[2:4].astype(np.float32) / 65535
    expected_alpha = np.broadcast_to(np.linspace(0, 1, 32, dtype=np.float32), (2, 16, 32))
    for name, channels in (("fg", 3), ("cutout", 4)):
        path = snapshot[name]
        assert snapshot.entries[name]["start_frame"] == 2
        assert snapshot.entries[name]["native_fps"] == 50
        if output_format == "exr":
            decoded = np.stack([cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                                for p in sorted(path.glob("*.exr"))])
            np.testing.assert_array_equal(decoded[..., 2::-1], expected_rgb)
            if channels == 4:
                np.testing.assert_array_equal(decoded[..., 3], expected_alpha)
        else:
            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
                "-pix_fmt", "rgb48le" if channels == 3 else "rgba64le", "pipe:1",
            ])
            decoded = np.frombuffer(raw, dtype="<u2").reshape(2, 16, 32, channels) / 65535
            np.testing.assert_allclose(decoded[..., :3], expected_rgb, atol=.005)
            if channels == 4:
                np.testing.assert_allclose(decoded[..., 3], expected_alpha, atol=.002)


@pytest.mark.parametrize("source_kind", ["png16", "float_exr"])
def test_original_rgb_image_sequence_preserves_precision_and_replaces_input_alpha(
    monkeypatch, tmp_path, source_kind
):
    _install_source_rgb_pipeline(monkeypatch)
    source = tmp_path / "plate"
    source.mkdir()
    if source_kind == "png16":
        rgba = np.arange(16 * 32 * 4, dtype=np.uint16).reshape(16, 32, 4) + 30000
        expected_rgb = rgba[..., :3].astype(np.float32) / 65535
        extension = ".png"
    else:
        rgba = np.linspace(-.2, 4, 16 * 32 * 4, dtype=np.float32).reshape(16, 32, 4)
        expected_rgb = rgba[..., :3].copy()
        extension = ".exr"
    assert cv2.imwrite(str(source / ("frame" + extension)), rgba[..., [2, 1, 0, 3]])
    cfg = _config(tmp_path, outputs=("fg", "cutout"))
    cfg.color_output = "source_rgb"
    cfg.input_color_space = "arri_logc4_awg4"
    cfg.exr_dtype = "half"
    cfg.despill_strength = 1
    cfg.model_scale = .5
    snapshot = _run(_Model(), source, tmp_path / "out", cfg)
    for name in ("fg", "cutout"):
        decoded = cv2.imread(str(next(snapshot[name].glob("*.exr"))), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(decoded[..., 2::-1], expected_rgb)
        if name == "cutout":
            expected_alpha = np.broadcast_to(np.linspace(0, 1, 32, dtype=np.float32), (16, 32))
            np.testing.assert_array_equal(decoded[..., 3], expected_alpha)


def test_partial_write_and_release_failures_do_not_publish_or_mask_primary_error(
    monkeypatch, tmp_path
):
    _install_fake_pipeline(monkeypatch)
    source = _make_source(tmp_path / "source")
    output = tmp_path / "output"
    before = _run(_Model(), source, output, _config(tmp_path))
    manifest_path = output / "source_color.json"
    previous_manifest = manifest_path.read_bytes()

    actual_writer = runtime.ExrSequenceWriter
    release_attempts = []

    def failing_writer(*args, **kwargs):
        writer = actual_writer(*args, **kwargs)
        writer_name = Path(args[0]).name
        actual_write_many = writer.write_many
        actual_release = writer.release

        def write_many(frames):
            if writer_name == "source_fg_exr":
                raise OSError("synthetic inference write failure")
            return actual_write_many(frames)

        def release(abort=False):
            release_attempts.append((writer_name, abort))
            try:
                return actual_release(abort=abort)
            finally:
                raise RuntimeError(f"synthetic cleanup failure: {writer_name}")

        writer.write_many = write_many
        writer.release = release
        return writer

    monkeypatch.setattr(runtime, "ExrSequenceWriter", failing_writer)
    with pytest.raises(OSError, match="synthetic inference write failure"):
        _run(_Model(), source, output, _config(tmp_path))

    assert {name for name, _abort in release_attempts} == {"source_alpha_exr", "source_fg_exr"}
    assert all(abort for _name, abort in release_attempts)
    assert manifest_path.read_bytes() == previous_manifest
    after = read_outputs(output, source, "source")
    assert after == before
    assert not list((output / ".staging").glob("*"))


def test_close_readers_attempts_all_and_preserves_active_error(capsys):
    calls = []

    class BadReader:
        def __init__(self, name):
            self.name = name

        def close(self):
            calls.append(self.name)
            raise RuntimeError(f"close failed: {self.name}")

    first, second = BadReader("first"), BadReader("second")
    primary = ValueError("inference failed")
    try:
        raise primary
    except ValueError:
        runtime._close_readers(first, None, second)
    assert calls == ["first", "second"]
    captured = capsys.readouterr()
    assert "close failed: first" in captured.out
    assert "close failed: second" in captured.out


@pytest.mark.parametrize("frame_name", ["cutout_000000.exr", "shot_cutout_000000.exr"])
def test_ofx_engine_consumes_committed_path_returned_by_runtime(monkeypatch, frame_name):
    from ofx.worker import Engine, FrameKeyer
    from corridorkey import color_utils

    engine = object.__new__(Engine)
    FrameKeyer.__init__(engine)  # result cache, without loading a model
    engine._chunking = None
    engine.device = torch.device("cpu")
    engine.model = _Model()
    pixels = np.zeros((2, 2, 4), dtype=np.float32)
    pixels[..., :3] = (0.2, 0.4, 0.6)
    pixels[..., 3] = 0.8
    observed = {}

    def fake_run_inference(_model, _input, output_dir, *_args, **_kwargs):
        generation = Path(output_dir) / "renders" / "committed-generation" / "cutout_exr"
        generation.mkdir(parents=True)
        # cv2 stores the EXR as BGRA; Engine.key converts the returned frame to RGBA.
        rendered = np.zeros((2, 2, 4), np.float32)
        rendered[..., :3] = (0.75, 0.5, 0.25)
        rendered[..., 3] = 0.5
        assert cv2.imwrite(str(generation / frame_name), rendered)
        observed["returned"] = generation
        return OutputSnapshot({"cutout": generation}, {"schema_version": 2})

    monkeypatch.setattr(runtime, "run_inference", fake_run_inference)
    result = engine.key(pixels, linear=False, despill=0.0)
    assert observed["returned"].name == "cutout_exr"
    np.testing.assert_allclose(
        result[..., :3], color_utils.linear_to_srgb(
            np.broadcast_to(np.array([0.25, 0.5, 0.75], np.float32), (2, 2, 3)).copy()),
        atol=1e-6,
    )
    np.testing.assert_allclose(result[..., 3], 0.4, atol=1e-6)


def test_cli_rejects_invalid_stride_before_loading_model(monkeypatch, tmp_path):
    import infer

    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    output_dir = tmp_path / "outputs"
    loaded = []
    monkeypatch.setattr(sys, "argv", [
        "infer.py", "--input", str(input_dir), "--output_dir", str(output_dir),
        "--hann_chunk", "2", "--hann_stride", "3",
    ])
    monkeypatch.setattr(infer, "load_model", lambda *a, **k: loaded.append(True))
    with pytest.raises(SystemExit) as exc:
        infer.main()
    assert exc.value.code == 2
    assert loaded == []



class _HdrStage2(_Stage2):
    def forward(self, rgb, _baton):
        from corridorkey.color_utils import linear_to_asinh
        b, t, _, h, w = rgb.shape
        scene = torch.logspace(np.log10(.18), np.log10(16), w, device=rgb.device)
        scene = scene.view(1, 1, 1, 1, w).expand(b, t, 3, h, w)
        alpha = torch.linspace(0, 1, w, device=rgb.device).view(1, 1, 1, 1, w).expand(b, t, 1, h, w)
        return torch.cat((alpha, linear_to_asinh(scene)), dim=2)


@pytest.mark.parametrize('policy', ['processed_working', 'processed_source', 'source_rgb'])
@pytest.mark.parametrize('scope', ['off', 'sdr', 'all'])
def test_export_mapping_policy_preserves_scene_source_and_alpha(monkeypatch, tmp_path, policy, scope):
    from corridorkey.display_mapping import map_scene_to_display_linear
    from corridorkey.camera_color import encode_from_working
    monkeypatch.setattr(runtime, 'hann_stage1_stream', _fake_hann)
    source = _make_source(tmp_path / 'source', count=1)
    model = _Model()
    model.stage2 = _HdrStage2()
    cfg = _config(tmp_path, outputs=('fg', 'cutout', 'alpha', 'checker'))
    cfg.color_output = policy
    cfg.input_color_space = 'sony_slog3_sgamut3_cine'
    cfg.display_mapping = 'opendrt_base'
    cfg.mapping_output = scope
    cfg.despill_strength = 0
    out = _run(model, source, tmp_path / 'out', cfg)
    pixels = {key: cv2.imread(str(next(folder.glob('*.exr'))), cv2.IMREAD_UNCHANGED)
              for key, folder in out.items()}
    scene = np.broadcast_to(np.geomspace(.18, 16, 16)[None, :, None], (16, 16, 3)).astype(np.float32)
    if policy == 'source_rgb':
        expected = np.full_like(scene, 64 / 255)
        np.testing.assert_array_equal(pixels['fg'], expected)
        np.testing.assert_array_equal(pixels['cutout'][..., :3], expected)
    else:
        expected = scene
        if policy == 'processed_source':
            expected = encode_from_working(scene, cfg.input_color_space)[..., ::-1]
        np.testing.assert_allclose(pixels['fg'], expected, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(pixels['cutout'][..., :3], expected, rtol=2e-5, atol=2e-6)
    alpha = np.broadcast_to(np.linspace(0, 1, 16, dtype=np.float32), (16, 16))
    np.testing.assert_allclose(pixels['alpha'], alpha, atol=1e-7)
    np.testing.assert_array_equal(pixels['cutout'][..., 3], pixels['alpha'])
    # "all" is accepted only as a legacy API value and normalizes to sdr;
    # this test writes EXR, where display mapping must never be baked.
    assert cfg.mapping_output == ('sdr' if scope == 'all' else scope)
    baked = False
    assert out.entries['fg']['mapping_baked'] == baked
    assert out.entries['fg']['view_transform'] == (True if baked else cfg.display_mapping)
    assert out.entries['checker']['mapping_baked'] is False
    if scope != 'off':
        # EXR checker remains scene-linear and unmapped as well.
        checker_scene = scene
        if policy == 'source_rgb':
            from corridorkey.camera_color import decode_to_working
            checker_scene = decode_to_working(np.full_like(scene, 64 / 255), cfg.input_color_space)
        mapped = checker_scene[..., ::-1]
        checker = runtime.make_checker(16, 16).transpose(1, 2, 0)[..., ::-1]
        bg = runtime.cu.srgb_to_linear(np.ascontiguousarray(checker))
        expected_checker = mapped * alpha[..., None] + bg * (1 - alpha[..., None])
        np.testing.assert_allclose(pixels['checker'], expected_checker, atol=1e-5)


def test_source_rgb_exr_skips_despill_camera_encode_and_display_mapping(monkeypatch, tmp_path):
    _install_source_rgb_pipeline(monkeypatch)
    source = _make_source(tmp_path / 'source', count=1)
    seen_render_outputs = []

    def alpha_only(meta, outputs, checker, logits):
        seen_render_outputs.append(set(outputs))
        return _fake_render(meta, outputs, checker, logits)

    monkeypatch.setattr(runtime, '_render_predictions_exr_torch', alpha_only)
    monkeypatch.setattr(runtime, '_despill_average_torch',
                        lambda *_a, **_k: pytest.fail('despill must not run for source_rgb EXR'))
    monkeypatch.setattr(runtime, '_encode_rendered_camera_source',
                        lambda *_a, **_k: pytest.fail('camera encoding must not run for source_rgb EXR'))
    monkeypatch.setattr('corridorkey.display_mapping.map_scene_to_display_linear',
                        lambda *_a, **_k: pytest.fail('OpenDRT must not run for source_rgb EXR'))
    cfg = _config(tmp_path, outputs=('fg', 'cutout', 'alpha'))
    cfg.color_output = 'source_rgb'
    cfg.input_color_space = 'sony_slog3_sgamut3_cine'
    cfg.display_mapping = 'opendrt_base'
    cfg.mapping_output = 'all'  # Historical callers are normalized safely.
    cfg.despill_strength = 1
    snapshot = _run(_Model(), source, tmp_path / 'out', cfg)
    assert cfg.mapping_output == 'sdr'
    assert seen_render_outputs == [{'alpha'}]
    rgb = cv2.imread(str(next(snapshot['fg'].glob('*.exr'))), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(rgb[..., 2::-1], np.full((16, 16, 3), 64 / 255, np.float32))


def test_mapped_prores_keeps_highlights_and_matches_srgb_encoding_of_mapped_exr(monkeypatch, tmp_path):
    if not shutil.which('ffmpeg'):
        pytest.skip('FFmpeg is required')
    from corridorkey.display_mapping import map_scene_to_display_linear
    monkeypatch.setattr(runtime, 'hann_stage1_stream', _fake_hann)
    source = _make_source(tmp_path / 'source', count=1)
    model = _Model()
    model.stage2 = _HdrStage2()
    cfg = _config(tmp_path, outputs=('fg', 'cutout'))
    cfg.output_format = 'prores'
    cfg.display_mapping = 'opendrt_standard'
    cfg.mapping_output = 'sdr'
    cfg.input_color_space = 'arri_logc4_awg4'
    cfg.despill_strength = 0
    out = _run(model, source, tmp_path / 'out', cfg)
    scene = np.broadcast_to(np.geomspace(.18, 16, 16)[None, :, None], (16, 16, 3)).astype(np.float32)
    expected = runtime.cu.linear_to_srgb(map_scene_to_display_linear(scene, cfg.display_mapping))
    for name in ('fg', 'cutout'):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(out[name]), '-f', 'rawvideo',
                              '-pix_fmt', 'rgba64le', 'pipe:1'], check=True, capture_output=True).stdout
        rgba = np.frombuffer(raw, '<u2').reshape(16, 16, 4).astype(np.float32) / 65535
        np.testing.assert_allclose(rgba[..., :3], expected, atol=.006)
        assert (np.diff(rgba[8, :, 0]) > 0).all()
        assert out.entries[name]['mapping_baked']
        assert out.entries[name]['view_transform'] is True
        if name == 'cutout':
            np.testing.assert_allclose(rgba[..., 3], np.linspace(0, 1, 16)[None].repeat(16, 0), atol=.002)


def test_source_rgb_alpha_only_does_not_decode_unused_output_rgb(monkeypatch, tmp_path):
    _install_fake_pipeline(monkeypatch)
    source = _make_source(tmp_path / "source")
    monkeypatch.setattr("corridorkey.camera_video.read_frame_dir_codes",
                        lambda *_a, **_k: pytest.fail("Alpha-only output must not reread source RGB"))
    cfg = _config(tmp_path, outputs=("alpha",))
    cfg.color_output = "source_rgb"
    snapshot = _run(_Model(), source, tmp_path / "out", cfg)
    assert set(snapshot) == {"alpha"}
    matte = cv2.imread(str(next(snapshot["alpha"].glob("*.exr"))), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(matte, np.full((16, 16), .625, np.float32))


class _GreenStage2(_Stage2):
    def forward(self, rgb, _baton):
        b, t, _, h, w = rgb.shape
        scene = torch.tensor([.1, .9, .2], device=rgb.device).view(1, 1, 3, 1, 1).expand(b, t, 3, h, w)
        alpha = torch.linspace(0, 1, w, device=rgb.device).view(1, 1, 1, 1, w).expand(b, t, 1, h, w)
        return torch.cat((alpha, runtime.cu.linear_to_asinh(scene)), dim=2)


@pytest.mark.parametrize('policy', ['processed_working', 'processed_source'])
def test_saved_exr_fg_matches_cutout_rgb_with_despill(monkeypatch, tmp_path, policy):
    monkeypatch.setattr(runtime, 'hann_stage1_stream', _fake_hann)
    source = _make_source(tmp_path / 'source', count=1)
    model = _Model()
    model.stage2 = _GreenStage2()
    cfg = _config(tmp_path, outputs=('fg', 'cutout', 'alpha'))
    cfg.color_output = policy
    cfg.input_color_space = 'arri_logc4_awg4'
    cfg.display_mapping = 'opendrt_base'
    cfg.despill_strength = .75
    outputs = _run(model, source, tmp_path / 'out', cfg)
    pixels = {key: cv2.imread(str(next(folder.glob('*.exr'))), cv2.IMREAD_UNCHANGED)
              for key, folder in outputs.items()}
    np.testing.assert_array_equal(pixels['fg'], pixels['cutout'][..., :3])
    np.testing.assert_array_equal(pixels['alpha'], pixels['cutout'][..., 3])
    expected = np.array([.38125, .3375, .48125], np.float32)  # [R,G,B], despill=.75
    if policy == 'processed_source':
        from corridorkey.camera_color import encode_from_working
        expected = encode_from_working(expected[None], cfg.input_color_space)[0]
    np.testing.assert_allclose(pixels['fg'][0, 0, ::-1], expected, atol=2e-6)


@pytest.mark.parametrize('linear', [False, True])
@pytest.mark.parametrize('mapping', ['legacy', 'opendrt_base'])
def test_video_fg_cutout_share_transfer_metadata_and_despill(monkeypatch, tmp_path, linear, mapping):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('FFmpeg required')
    monkeypatch.setattr(runtime, 'hann_stage1_stream', _fake_hann)
    source = _make_source(tmp_path / 'source', count=1)
    model = _Model()
    model.stage2 = _GreenStage2()
    cfg = _config(tmp_path, outputs=('fg', 'cutout'))
    cfg.output_format = 'prores'
    cfg.cutout_linear = linear
    cfg.display_mapping = mapping
    cfg.despill_strength = .75
    outputs = _run(model, source, tmp_path / 'out', cfg)
    decoded = {}
    for key, path in outputs.items():
        stream = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(path)],
                                          capture_output=True, check=True, text=True).stdout)['streams'][0]
        assert stream['color_transfer'] == ('linear' if linear else 'iec61966-2-1')
        assert outputs.entries[key]['profile'] == ('linear_rec709' if linear else 'srgb')
        assert outputs.entries[key]['mapping_baked'] == (mapping != 'legacy')
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'rawvideo',
                              '-pix_fmt', 'rgba64le', 'pipe:1'], capture_output=True, check=True).stdout
        decoded[key] = np.frombuffer(raw, '<u2').reshape(16, 16, 4).astype(np.float32) / 65535
    np.testing.assert_allclose(decoded['fg'][..., :3], decoded['cutout'][..., :3], atol=.006)
    expected = np.array([.38125, .3375, .48125], np.float32)
    if mapping != 'legacy':
        from corridorkey.display_mapping import map_scene_to_display_linear
        expected = map_scene_to_display_linear(expected[None], mapping)[0]
    if not linear:
        expected = runtime.cu.linear_to_srgb(expected)
    np.testing.assert_allclose(decoded['fg'][0, 0, :3], expected, atol=.006)
