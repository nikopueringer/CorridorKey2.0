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

Local real-video and numerical validation results will be recorded after checks complete.
