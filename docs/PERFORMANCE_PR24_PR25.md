# PR24/PR25 integration and Windows desktop build

Based on varien199x's upstream PRs [24](https://github.com/nikopueringer/CorridorKey2.0/pull/24)
(27c949d) and [25](https://github.com/nikopueringer/CorridorKey2.0/pull/25) (012a06f).
The upstream benchmarks used synthetic weights. Measure this fork with real checkpoints;
head-only speedups are not end-to-end video speedups.

The integration retains Metal query chunking and native attention selection. Functional
sliced QKV/alpha projections apply our separate Metal bias addition. CUDA query chunking
is bypassed only after PyTorch checks eligibility of the actual Q/K/V tensors. Unshifted
padded windows use valid rectangles; shifted regions keep their existing isolation.

Foundation features are cached on CPU until their last use in the actual execution order.
This preserves the pivot overlap across a hint_frame forward/backward run and evicts
finished frames. The alpha head computes only the span needed by forward/backward carry;
its default API still returns all channels and the bottleneck. RVM weights are offloaded
after their prepass and explicitly restored on the next job, including normal-memory mode.
RoPE caches are bounded, disabled under grad, and cleared on train/device/dtype changes.

Windows packaging: scripts/build_windows.ps1 produces a relocatable standalone Python
bundle with CUDA 12.8 PyTorch, desktop UI, FFmpeg and OpenDRT. First-run models live outside
the bundle. The Windows package does not include the POSIX Resolve OFX plugin. CI checks
relocation, GUI startup, queue behavior, inference imports and numerical CPU tests; a
Windows CUDA GPU is not available on the hosted runner.

## Native validation — 2026-12-03

Baseline: `e0fbe56`. Same real runtime weights on both machines:
`c43596de98cc8866d577c8a9f9ea239acdf3f7a130ff24e25db4375a50590436`.

A 24-frame excerpt of actual 6K ProRes camera footage was downscaled to 1920×1080
and stored losslessly as FFV1. Internal padded size: 1920×1152; Hann chunk/stride
8/4; stage-2 batch 1; real model checkpoints; float EXR alpha and foreground.
Times exclude model loading. Forward follows a warmup. These are paired runs on
shared workstations, not a statistically controlled throughput study.

| Device / mode | Before | After | Speed ratio |
| --- | ---: | ---: | ---: |
| RTX 5070 / forward | 15.30 s | 14.93 s | 1.03× |
| RTX 5070 / interior hint | 18.96 s | 18.99 s | 1.00× |
| RTX 5070 / low memory | 21.13 s | 20.72 s | 1.02× |
| M3 Max / forward | 165.45 s | 163.91 s | 1.01× |
| M3 Max / interior hint | 157.94 s | 151.78 s | 1.04× |
| M3 Max / low memory | 127.80 s | 76.05 s | 1.68× |

CUDA peak allocated memory in 1080p normal mode was 4576.6 → 4570.4 MiB;
low-memory mode was 2791.5 → 2841.6 MiB. The faster attention paths do not
uniformly reduce peak memory. A separate 640×360 run reduced normal-mode peak
allocation from 2591.3 to 2517.5 MiB. No large end-to-end CUDA speedup was observed.

All requested output frames were present and finite. The broad mode matrix used
a coarse reference; an additional 12-frame 640×360 test used an actual subject
matte at frame 6 and checked frames before and after it on both devices. The
forward/backward masks were visually compared, including frames 0, 6 and 11.
Tests also prove one foundation evaluation per source frame for both execution
directions, irregular final windows and no-overlap windows (40 → 24 evaluations
in the 1080p five-window case).

Results are not bit-identical. At 1080p, mean alpha differences were about
0.00010–0.00053, with isolated maxima up to 0.055. Repeating the unmodified CUDA
baseline also produced differences (640p forward alpha max 0.0234, reference
alpha max 0.00391); therefore these are numerical regression checks, not a claim
of exact equivalence or an exhaustive matte-quality certification. Nonzero-weight
module tests independently compare padding, sliced projections/bias, recurrent
state carry and alpha heads against their original operations.

Local suites: Linux **591 passed, 47 skipped**; native Apple Silicon **622 passed,
16 skipped**. Hardware-specific skips cover the other GPU backend and optional
native extension. Current CI also passed Linux CPU runtime tests (**580 passed,
58 skipped**), Linux OFX, and the relocated macOS 26 app/OFX with Metal enabled
(**622 passed, 16 skipped**). The additional macOS 15 matrix job remains queued.

Raw timings and pixel statistics are in
[validation/2026-12-03/inference-results.json](validation/2026-12-03/inference-results.json).
User footage, masks and model weights are not included in the repository.

Windows validation uncovered an asynchronous EXR failure which could strand an
idle writer dispatcher. Shutdown now delivers its sentinel even after a pool
thread records an error; a dedicated late-failure regression test covers it.
The Windows launcher supplies `OPENCV_IO_ENABLE_OPENEXR` before Python starts,
and bundle self-tests now write/read an actual float EXR. See the
[OpenCV environment reference](https://docs.opencv.org/4.11.0/d6/dea/tutorial_env_reference.html).
Windows CI passed **91 tests, 18 skipped** on the relocated archive after the original
build directory was removed. Its self-test checked GUI startup, native OpenDRT,
FFmpeg/ffprobe and float EXR round-trip. Package source commit: `bc5ef9c`.
[Windows build and checks](https://github.com/dimmmmmmmer/CorridorKey2.0/actions/runs/47171694742)
([artifact](https://github.com/dimmmmmmmer/CorridorKey2.0/actions/runs/47171694742/artifacts/15758312926)).
The artifact includes a SHA-256 sidecar. Actual CUDA inference on a Windows machine
remains untested; GPU inference was exercised on Linux and macOS.
