# Community desktop and OFX 0.2.0 release candidate

This community build uses the public CorridorKey 2.0 model and is separate from
the official paid plugin. The release candidate consolidates the November 27
features and the December 1 release checks. Keep the existing model assets;
there is no model-weight migration.

## Changes

- Per-clip settings, In/Out ranges and a reference-frame matte that can propagate
  forward and backward through overlapping temporal windows.
- Previous render takes, preview and restore; settings for queued clips remain
  editable while another clip renders.
- Live single-frame key preview, wipe and side-by-side comparison, diagnostics,
  internal resolution controls, green/blue despill and premultiplied cutouts.
- OFX temporal context (3/5/9 frames), resident GPU weights and cached despill.
- Automatic memory retry now checks the profile that actually failed after
  automatic sizing. It stops at the smallest profile and reports the correct one.
- Failed take archival cleans up files already moved out of the publication
  backup, avoiding invisible takes that accumulate on disk.
- Live decoding rejects late results from another clip. Comparisons, tab
  changes and Set In/Out/Hint use the source frame number for trimmed outputs;
  frames outside another output's range are not compared to a clamped endpoint.
- Linux CI exercises the Python runtime, GUI and socket protocol in addition
  to the native OFX host boundary.

## Linux validation — December 1, 2026

Hardware: RTX 5070, 12 GiB; NVIDIA driver 580.173.02; Python 3.12.16;
DaVinci Resolve Studio 21.2.0.6. Checks ran on the local Linux workstation.

- Python suite: 555 passed, 39 skipped (Apple GPU checks).
- Release OFX build and CTest mock host passed.
- Real CUDA socket inference passed for single-frame, 3-frame temporal,
  half-resolution and low-memory requests. Float results are finite with alpha
  in 0–1. A 3840×2160 single-frame request took 10.87 s; a 3-frame temporal
  request at half internal resolution took 12.25 s. These are individual smoke
  measurements, not general performance guarantees.
- Resolve discovered the plugin and delivered matte and keyed temporal EXRs
  through a Fusion effect on a timeline. Both two-frame outputs decoded at
  640×360; matte RGB channels matched and keyed alpha spanned 0–1.
- Native X11 GUI completed live preview, wipe comparison, a five-frame selected
  range with an interior reference matte, editing the next queued clip, EXR and
  ProRes output, premultiplied rerender, bit-identical take restore and session
  restart. The GUI process remained free of PyTorch imports.

A separate native Apple Silicon run passed 586 tests with 8 skips (Linux/CUDA
checks and the optional, unbuilt native attention extension). This used the
bundled Python runtime and freshly built OpenDRT against the release source;
it does not establish full-model or Resolve rendering coverage on macOS.

## Build and install

Build archives from a committed checkout on Linux x86-64:

```bash
./scripts/package_linux.sh 0.2.0-rc1
```

The source archive contains the desktop app and worker source; run
`./scripts/setup_linux.sh` in the extracted folder to install dependencies and
download model assets. It is not a self-contained Python/CUDA distribution.
The separate OFX archive contains only the native plugin and notices. Use the
matching source/worker and follow [the OFX installation guide](../ofx/README.md).
`SOURCE_COMMIT.txt` and `SHA256SUMS` identify the packaged source and archives.
The packaging command refuses to overwrite an existing release directory.

Existing checkouts can continue using their `venv/`, `weights/` and `vfms/`.
Restart the GUI and OFX engine after updating. Back up the installed OFX bundle
before replacing it, then restart Resolve. The effect identifier is unchanged,
so saved projects retain their effect instances.

## Scope and limits

This is a release candidate. GPU/host smoke checks cover the Linux workstation
above, not a complete camera-format, long-clip or hardware matrix. Mac packaging
and MPS tests are separate from full-model inference and rendering in Resolve
on Apple Silicon. Windows and AMD GPU validation are outside this release.
Temporal OFX is offline processing; each requested output keys its entire
context window. Live GUI preview is approximate and does not replace a full
queue render with temporal context and camera-colour settings.
