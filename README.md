# CorridorKey 2.0

Welcome to CorridorKey 2.0! You may rest easy, weary artist. The green beast has been slain. The CorridorKey 2.0 model was designed and trained by Zachary Harris, in direct collaboration with Niko and Corridor Digital.

# Check out our official plugin!

The most requested feature we've heard this year- "Can you make a plugin for my favorite software?

...yes! Finally!

Led by Ale Alvaro, we now have a plugin (and stand-alone app) available for almost every media software package. A one-time purchase gets you access to ALL OF THEM.
**[corridorkey.com](https://corridorkey.com)**

...And for those of you that want to experiment, tinker, and build your own python tools, welcome to the CorridorKey 2.0 repo! You may use this model and software freely, for commercial or personal work. See the license for more details, but that's it in a nutshell. Enjoy!

Any business or research inquiries for Zac can be directed to z.brooks.harris@gmail.com


## Community desktop builds and Resolve OpenFX (experimental)

See the [0.2.0 release candidate notes](docs/RELEASE_0.2.0.md) for changes,
verified Linux workflows, packaging and current validation limits.

This branch continues the desktop GUI from PR #8 and adds Linux x86-64 and Apple Silicon
OpenFX bridges for DaVinci Resolve. See [Linux setup, build and usage](ofx/README.md).
The GUI retains temporal processing and hints; OFX currently keys individual
frames through a separate local CUDA or MPS worker. This community build is separate
from the official paid plugin. Apple Silicon packaging includes bundled Python
and an MPS backend: [Mac build, validation status and usage](packaging/macos/README.md).
See the [review of all upstream pull requests](docs/PR_REVIEW.md) for integration decisions.

The desktop queue shows live elapsed processing time and phase-specific estimates
after enough completed work is available. Completion records total and keying time
per clip, plus the queue's total time. Low-VRAM stage-two inference has its own
progress; finishing the encoder does not display an unsupported ETA.

Render results are ordinary files directly inside each output folder; EXR frames
are one directory level below. No output links are created. Render settings remain
in the colour JSON.
Cancellation and write errors preserve the last successful output. New source-specific output folder names avoid
collisions between identically named clips. See [output storage and compatibility](docs/CAMERA_COLOR.md).

## Setup

### Apple Silicon Mac

Use native arm64 Python 3.12, a macOS version with Metal bfloat16 support
(macOS 14 or later), and `ffmpeg` on your `PATH`. From the repository root:

```sh
python3.12 -m venv venv
source venv/bin/activate
pip install torch==2.9.1 torchvision==0.24.1
pip install -r requirements.txt
python scripts/download_weights.py
python infer.py --input /path/to/clip.mp4 --output_dir /path/to/output
```

The existing CLI automatically selects Metal when CUDA is unavailable.
Metal uses synchronous uploads and the CPU area-resize operator for dimensions
unsupported by Metal's adaptive pooling. The CUDA execution path is unchanged.
The Mac dependencies select a tested OpenCV decoder to avoid corrupted final
rows in YUV444 video with the older Apple Silicon wheel.

On macOS 15 or later, optional native MPSGraph attention reduces attention
memory and improves throughput. With Apple's command-line developer tools
installed, build it in the same Python environment before running inference:

```sh
python scripts/build_mps_attention.py
```

Rebuild after changing PyTorch or moving the environment. A missing or
incompatible library uses the bounded PyTorch path. Set
`CORRIDORKEY_MPS_NATIVE_ATTENTION=0` to disable native attention for comparisons.

Automatic memory selection reserves headroom for unified memory and reduces
foundation, attention, and MLP batches on smaller Macs. Existing explicit Hann
and low-VRAM settings retain control. Metal allocation limits remain enabled;
explicit `PYTORCH_MPS_HIGH_WATERMARK_RATIO` / `PYTORCH_MPS_LOW_WATERMARK_RATIO`
settings are respected.

A 302-frame 3840×2160 clip completed on a 24 GiB M2 with native attention:
3 h 58 min end to end, 11.96 GiB sampled inference-process peak (excluding
separate FFmpeg processes). Both output videos decoded all 302 frames at native
resolution. Model weights and resolution were preserved. This remains a slow
offline workflow; automatic settings can use shorter temporal context.
Native attention can introduce floating-point differences, and identical
CUDA/Metal pixels are not guaranteed.

### NVIDIA CUDA

You need an NVIDIA GPU (currently RTX 30-series or newer) with at least 4 GB of VRAM
for footage up to 1440p, or 6 GB for 4K, `ffmpeg` on your PATH, and a Python
environment with CUDA-enabled PyTorch installed. On smaller cards, see [Long Clips And Low VRAM](#long-clips-and-low-vram).
This package was tested with:

```
torch==2.9.1
torchvision==0.24.1
```

From the repository root, create an environment, install PyTorch and the
remaining dependencies, and download the model weights (about 5 GB):

```
python -m venv venv
source venv/bin/activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/download_weights.py
```

The download script fetches:

- the CorridorKey 2.0 weights from
  [Hugging Face](https://huggingface.co/nikopueringer/CorridorKey2.0) into
  `weights/`
- the three frozen foundation models CorridorKey builds on, from their original
  publishers, into `vfms/`: C-RADIOv4-SO400M (NVIDIA), MoGe-2 ViT-B
  (Microsoft), and RVM small (Google DeepMind)

After that everything loads from those local folders.

## Drag-And-Drop Launcher

The easiest way to run CorridorKey is to drag a clip, a frame-sequence folder,
or a folder of clips onto the launcher in the repository root:

- **Windows:** `CorridorKey_DRAG_CLIPS_HERE.bat`
- **Linux:** `CorridorKey_DRAG_CLIPS_HERE.sh` (or run it in a terminal and drop
  the clip into the terminal when asked)

It walks you through the inference mode, outputs, and GPU memory profile, then
runs the job. The launcher uses the `venv` created during setup if it exists.
It also picks up companion hint files next to the input automatically
(`<clip>FrameHint.png` for a first-frame hint, `<clip>_AlphaHint.mp4` for a
full hint video).

You can also start the same guided session directly:

```
python run_interactive.py /path/to/clip.mp4
```

## Desktop App

There is also a desktop UI in `gui/`: a clip queue, a viewer for the input and
every output, and the settings described below as controls. It runs the same
`infer.py` underneath, one clip at a time.

![The CorridorKey 2.0 desktop UI](gui/screenshot.png)

- **Windows:** double-click `gui/CorridorKey.bat`, or drag clips onto it
- **Linux:** `gui/CorridorKey.sh`
- **Any platform:** `python -m gui [clip_or_folder ...]` from the repository root

Install the GUI toolkit with `pip install -r requirements-gui.txt` (the Windows launcher can also install it on first run). To add a Start Menu entry
and a desktop shortcut with the CorridorKey icon (an applications-menu entry on
Linux), run this once:

```
python -m gui.shortcut
```

Companion hint files are picked up the same way the drag-and-drop launcher
finds them, and each clip's hint can be changed in the inspector.

Click **Run queue** to render standalone clips. **Start OFX engine** serves the
Resolve plugin. The viewer shows the decoded video FPS, frame count, size and
duration; **Sequence FPS** only controls folders of still frames. The **Cutout**
tab displays straight alpha over a checker, including ProRes 4444 output.

The desktop queue is saved automatically when clips, hints, camera profiles,
settings or job statuses change. After restarting, **Run queue** continues the
pending clips and skips completed ones. An interrupted clip starts from its
first frame; intermediate neural-model state is not a resumable checkpoint.
Failed clips retain their error and can be retried with **Run again** in the
clip's context menu. To rerender completed clips, use that same explicit action.
Missing media stays in the queue so its drive can be reconnected.

**Export queue…** saves a readable UTF-8 JSON text file with clip order, source
and hint paths, camera profiles, render settings and statuses. **Load queue…**
restores it, asking before replacing a nonempty queue. Loading is available when
rendering is stopped and never starts a render automatically. Completed clips
stay completed; running or stopped clips become pending and restart from frame
one. The file references media and outputs; it does not copy them. Exported paths
are absolute. If edited to be relative, paths resolve beside the queue file.
JSON text can use a `.json` or `.txt` filename; missing media is kept in the list.

If a render survives a GUI crash, the reopened app waits for it to finish and
recovers its completion status before allowing another render. Queue state and
the latest render log live in the application's data directory, outside the
output folders. A second GUI cannot overwrite the same saved queue.

**GPU memory → Auto** sizes each clip's window to available memory. If a render
runs out of GPU memory, the queue pauses and leaves later clips pending; adjust
the memory settings and use **Run again** on the failed clip before continuing.

Some DNxHR 444 files use variable Adaptive Color Transform (ACT), which the
FFmpeg decoder does not support. Such files can otherwise decode with a strong
pink/green cast despite returning frames successfully. The app and CLI reject
this known decoder error. Export those clips from Resolve as ProRes 4444 or EXR,
or use the OFX effect within Resolve at a supported processing resolution.

**Takes.** By default a new render replaces the previous one. Set **Keep previous
takes** (Output folder section of the settings, default 3, 0 = off) and each
re-render keeps the replaced outputs under `.corridorkey-takes/` in the clip's
output folder, up to that many per clip (oldest are pruned). When a clip has
takes the viewer shows a **Take** menu: pick one to look at it read-only, then
**Use this take** to make it the current output again (the render it replaces
becomes a take itself). Takes use extra disk space; the estimate line says when
they are kept.

## Camera log inputs

Each queued clip can select a camera transfer function and gamut. Mathematical
conversion feeds the model linear working RGB while preserving its HDR input
contract. Choose processed working colour, processed camera colour, or original
RGB with the new alpha. See [camera profiles, precision and output interpretation](docs/CAMERA_COLOR.md).

**Display mapping** offers eight OpenDRT looks with a saved output scope:
SDR working video + video checker, or preview only. EXR pixels are never
display-mapped; working-RGB EXRs keep scene-linear HDR values.
Alpha, original source RGB and camera-log foreground exports are not tone-mapped.
This experimental OpenDRT integration is submitted for upstream review. License
compatibility remains unresolved and needs review before merging or releasing
combined packages; see the camera workflow document.

## Quick Start

From the repository root:

```
python infer.py \
  --input /path/to/input.mp4 \
  --output_dir /path/to/output
```

This runs native-resolution inference with no external hint. By default it
writes:

- `alpha`: predicted matte as a video preview.
- `fg`: predicted foreground RGB as a video preview.

Native resolution is always preserved. The model reflect-pads internally to its
required shape quantum and crops back to the original size for output.

## Choosing An Inference Mode

CorridorKey can run with no hints, a single first-frame hint, or a full hint
video. The right mode depends on what information you have and how much you want
the model to decide for itself.

### No Hint

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_no_hint
```

Use this when no matte or object hint is available. The model decides what the
foreground subject is.

Tradeoffs:

- Fastest setup because no hint asset is needed.
- Useful for quick tests and simple shots.
- Less controlled when multiple plausible subjects are present.
- The model may make a different subject-selection decision than you intended.

### First-Frame Hint

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_frame1_hint \
  --hint_first_frame frame_0001_matte.png \
  --hint_quality 0.95
```

Use this when you can provide a good matte for the first frame. The hint should
be a single-channel matte or an image with an alpha channel: white means subject,
black means background.

#### Reference frame (`--hint_frame`)

The matte does not have to belong to the first frame. Pass
`--hint_frame N` (0-based, absolute source frame index) to say which frame the
`--hint_first_frame` matte describes, for example the frame where the subject is
clearest. The hint then propagates forwards and backwards from that frame:

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_ref_frame \
  --hint_first_frame frame_0240_matte.png \
  --hint_frame 240
```

`N` must lie inside the processed range (`--start_frame` / `--num_frames`) and
needs `--hint_first_frame`; with `--start_mode middle|random_middle` give an
explicit `--start_frame`. The default `-1` is the first processed frame (the
previous behaviour). For any other frame the stage-1 windows containing it run
first, forward to the end of the clip, then the earlier windows run in reverse
order with the model's own prediction carried backwards as the hint. Stage 2
then renders every frame from the stored batons, so this mode uses a scratch
file like `--low_vram` does. The manifest records the resolved `hint_frame`.
In the desktop app this is the Hint frame row (Reference-frame matte hint).

By default, Hann carry is enabled. This means the model uses its own predicted
auxiliary matte from overlapping Hann windows as a continuing hint signal after
the first explicit hint.

Tradeoffs:

- Usually the best practical mode when only a starting matte is available.
- Gives the model a clear object identity at the beginning of the shot.
- Can track through time without requiring a full hint video.
- Can drift if the shot is long, crowded, or has large occlusions.
- Larger Hann windows can improve continuity but cost more VRAM.

### Full Hint Video

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_full_hint \
  --hint_video hint_matte_video.mp4 \
  --hint_quality 0.95
```

Use this when you have a matte, roto pass, garbage matte, or other subject hint
for every frame.

Tradeoffs:

- Most controlled mode.
- Best when an external tool or artist pass already knows the intended subject.
- The output will tend to follow systematic bias in the hint, so a hint that is
  too eroded, too dilated, or attached to the wrong subject can steer the result
  in that direction.
- If you want the full hint video to be used directly on every pass, add
  `--no_carry_hint`. Otherwise, carried model hints are used on overlapping
  frames while explicit hints are still used for non-carried frames.

### Full Hint Video Without Carry

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_full_hint_no_carry \
  --hint_video hint_matte_video.mp4 \
  --hint_quality 0.95 \
  --no_carry_hint
```

Use this when the hint video is authoritative and you do not want the model's
previous-window predictions to feed back as hints.

Tradeoffs:

- More literal use of the provided hint video.
- Avoids feedback from an imperfect carried prediction.
- Gives up one of the temporal stabilization mechanisms used by the default
  setup.

## Hint Quality

`--hint_quality` tells the model how much to trust an explicit hint. It does not
change the hint image itself; it changes the conditioning value supplied to the
model.

Practical values:

- `0.95`: high-quality matte or artist-provided hint.
- `0.75`: rough but useful automated hint.
- `0.50` or below: loose hint, weak scribble-like mask, or unreliable source.

For carried Hann hints, use `--carry_hint_quality`. The default is `0.95`.

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_frame1_hint \
  --hint_first_frame frame_0001_matte.png \
  --hint_quality 0.95 \
  --carry_hint_quality 0.95
```

If a Hann window has no hints at all, the model receives the no-hint signal and
is asked to decide the subject. If a window has at least one hinted frame,
unhinted frames in that same window receive quality zero, meaning "there is a
hinted subject in this window, but this frame does not have its own explicit
hint."

## Hann Windows

Stage 1 runs on overlapping temporal windows and combines its hidden states with
a Hann-style taper. Stage 2 then streams the final full-resolution predictions
from those combined hidden states.

By default the window size is chosen automatically for each clip from the
free memory on your GPU and the clip's resolution, using the largest window
that fits (from `80/40` down to a single frame). The chosen values are printed at the start of the
run and saved in the settings log. To set them yourself:

```
--hann_chunk 80 --hann_stride 40
```

Passing `--hann_chunk` or `--low_vram` turns automatic selection off.

What the settings mean:

- `hann_chunk`: number of frames processed together by stage 1.
- `hann_stride`: distance between consecutive stage-1 windows.
- `80/40`: 50 percent overlap, the high-context maximum for a high-memory
  workstation GPU.
- `8/4`: lower VRAM and shorter temporal context, sometimes useful for memory
  pressure or quick testing.
- `1/1`: no stage-1 temporal window at all; each frame is keyed on its own.
  The lowest-memory setting.
- `48/24` or `24/12`: smaller alternatives if `80/40` is too heavy on a
  particular machine.
- Larger windows: often better temporal continuity, higher peak VRAM, more
  latency.
- Smaller windows: lower peak VRAM, weaker long-range temporal consistency.
- `96/48` was not stable at native 4K on the tested 96 GB card; `80/40`
  completed but used most of the available VRAM.

Example:

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_window_8 \
  --hann_chunk 8 \
  --hann_stride 4
```

## Outputs

Default outputs are `alpha` and `fg`.

Available output choices:

- `alpha`: matte preview.
- `fg`: processed foreground RGB with the selected despill, without alpha.
- `checker`: predicted foreground composited over a checkerboard with customizable despill applied.
- `cutout`: the same despilled foreground RGB plus predicted alpha, stored straight (un-premultiplied).

`raw_fg` and `foreground` remain accepted aliases for `fg`; despill applies to them too.

Select outputs explicitly:

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_review \
  --outputs alpha fg checker cutout
```

Performance note: each additional output requires more GPU rendering work and
more ffmpeg encoding. For fastest normal use, keep the default `alpha fg`. Add
`checker` or `cutout` for review renders.

### Keeping previous takes

`--keep_takes N` (0-50, default 0) keeps the last N renders of a clip that a new
render replaces, in `<output_dir>/.corridorkey-takes/`, instead of deleting them.
With the default 0 behaviour is unchanged. Only outputs that are re-rendered are
moved aside, and takes can be viewed and restored in the desktop app.

### Despill Strength

Use `--despill_strength` (value from `0.0` for no despill to `1.0` for full despill, defaults to `0.5`) to configure the despill amount applied equally to `fg`, `cutout` and `checker`, in working linear light. Foreground and Cutout share the same RGB; Cutout adds straight alpha.

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_despill \
  --outputs checker cutout \
  --despill_strength 0.75
```

Use `--despill_color {auto,green,blue}` (default `auto`, detected once per clip
from the first processed frame) and `--despill_method {average,max,min}`
(default `average`; `max` is gentler, `min` stronger). The resolved colour and
method are recorded in the colour manifest under `despill`.

### Premultiplied cutout

Cutout is straight by default. `--cutout_premultiplied` multiplies the Cutout
RGB by alpha for EXR (scene-linear) and ProRes 4444 (in the encoded sRGB or
linear video values). It also premultiplies source RGB when
`--color_output source_rgb` is used. The manifest records
`alpha_mode: "premultiplied"` or `"straight"` for the cutout.

### Internal resolution

`--model_scale S` (0.25 to 1.0, default 1.0; 0.667 and 0.5 are typical) runs the
model on a smaller frame for speed and memory. Alpha and foreground are
upsampled back to the native size; `source_rgb` output keeps native source RGB
and only upsamples alpha.

### Video RGB encoding

By default, working Foreground and Cutout video RGB use sRGB encoding.
For linear RGB in both outputs, pass:

```
--video_rgb_linear
```

`--cutout_linear` remains an alias; the option now applies to both FG and Cutout.
Alpha remains straight and linear. With OpenDRT enabled the linear RGB is
**display-linear**, not scene-linear HDR. Use EXR for unclipped scene values.

`--stage2_batch` controls how many final-resolution frames are run and rendered
together in stage 2. The default is `1`, which uses the least memory and was
no slower than larger batches in our tests.

- Higher values use more VRAM in stage 2, most noticeably at 4K.
- At 4K, stage 1 is usually the practical peak-memory path, so Hann window size
  often matters more than `--stage2_batch`.

## HDR EXR Output

The HDR contract below describes working-RGB EXR output. Display mapping is
never baked into EXR. Source-colour EXR can instead preserve the selected camera
encoding; **Original RGB + new alpha** stores decoded source RGB without a colour
round trip through the model.

By default, all outputs are ffmpeg-encoded preview videos. That path is
display-referred: values are clipped to `[0, 1]` and quantized for video
encoding (10-bit `yuv444p10le` x264 for `alpha`/`fg`/`checker`, ProRes 4444
for `cutout`). HDR values above 1.0 do not survive the video path.

For **ProRes 4444 MOV** for every selected result, use `--output_format prores`.
Cutout includes straight alpha; Foreground and Alpha are separate files. In the
desktop UI, select **Result format → ProRes 4444 · MOV**.

The checkerboard review movie can use a separate format: `--preview_format video`
writes it as MP4 even when the main result is EXR or ProRes. This is the desktop
default. `--preview_format match` uses the main format and remains the CLI default
for compatibility. These choices do not require a second model inference pass.

For full HDR float output, pass:

```
--output_format exr
```

Each selected output is then written as an OpenEXR image sequence in its own
subdirectory of the output directory (e.g. `<clip>_fg_exr/<clip>_fg_000000.exr`),
instead of a video file:

- `fg`, `cutout`, and `checker` color is unclamped scene-linear RGB. Values
  above 1.0 and negative values predicted by the model are preserved.
- `alpha` is a single-channel matte, clamped to `[0, 1]` (a matte is
  display-independent coverage, not HDR data).
- `cutout` is straight (un-premultiplied) linear RGB plus alpha in one RGBA
  EXR. `--cutout_linear` is irrelevant here: EXR output is always scene-linear.
- `--despill_strength` applies equally to `fg`, `cutout` and `checker`, computed in
  linear light.

Every EXR frame includes the clip name, output kind (`alpha`, `fg`, `cutout`,
or `checker`) and a six-digit frame number starting at `000000`. Existing
sequences with shorter frame names remain readable; their files are not renamed.

EXR pixel type defaults to `half` (float16, the VFX interchange standard).
Half cannot represent values above 65504, so half output is clamped to the
finite float16 range to avoid `inf` pixels. For extreme HDR values or full
float32 files, pass:

```
--exr_dtype float
```

Effective precision note: the network itself runs in bfloat16 (in the asinh
HDR domain), which bounds output accuracy to roughly 1–2% relative error
through most of the HDR range regardless of the EXR pixel type. `half` adds
at most ~0.05% on top of that; `float` adds none.

Typical HDR round trip from linear EXR plates:

```
python infer.py \
  --input /path/to/linear_exr_frames \
  --frame_dir_linear \
  --frame_dir_fps 24 \
  --output_format exr \
  --outputs alpha fg cutout \
  --output_dir out_hdr
```

Note that `--frame_dir_linear` matters on the input side: without it, EXR
frames are treated as display-coded and clipped to `[0, 1]` before the model
sees them. The runtime prints a warning if EXR input is read without the flag.
The configurable ffmpeg encoding options below apply to the MP4 outputs,
including `--preview_format video`. ProRes uses a fixed 4444 encoder profile.

## Video Encoding

Outputs are written through ffmpeg. Defaults:

```
--ffmpeg_codec libx264 --crf 12 --preset medium --pix_fmt yuv444p10le
```

Bit depth in the video path: frames are rendered in fp32 and piped to ffmpeg
as 16-bit raw video. The x264 preview outputs default to 10-bit 4:4:4
(`yuv444p10le`); pass `--pix_fmt yuv444p` if a playback target needs 8-bit
H.264. The `cutout` output is always ProRes 4444 with alpha, encoded from
10-bit input (decodes as 12-bit `yuva444p12le`). Video containers remain
display-referred and clipped to [0, 1] — use `--output_format exr` for
unclipped HDR.

Override these as needed for your pipeline. For example:

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_encoded \
  --ffmpeg_codec libx264 \
  --crf 10 \
  --preset slow \
  --pix_fmt yuv444p
```

## Long Clips And Low VRAM

You normally do not need to set anything here: with no memory flags,
CorridorKey measures the free memory on your GPU and picks the Hann window and
low-VRAM mode for each clip. As a guide, this is roughly what it selects
(window as chunk/stride):

| GPU memory | 720p | 1080p | 1440p | 4K |
|---|---|---|---|---|
| 4 GB | 4/2 low-VRAM | 2/1 low-VRAM | 1/1 low-VRAM | not enough memory |
| 6 GB | 24/12 low-VRAM | 8/4 low-VRAM | 4/2 low-VRAM | 2/1 low-VRAM |
| 8 GB | 24/12 low-VRAM | 8/4 low-VRAM | 8/4 low-VRAM | 4/2 low-VRAM |
| 12 GB | 80/40 low-VRAM | 24/12 low-VRAM | 8/4 | 8/4 low-VRAM |
| 16 GB | 80/40 | 48/24 low-VRAM | 24/12 low-VRAM | 8/4 low-VRAM |
| 24 GB | 80/40 | 48/24 | 48/24 low-VRAM | 8/4 |
| 32 GB | 80/40 | 80/40 | 48/24 | 24/12 |
| 48 GB | 80/40 | 80/40 | 80/40 | 48/24 low-VRAM |

On small cards it goes down to windows of only a few frames, or a single
frame, which gives up temporal context in stage 1 to save memory. Results
remain good, with somewhat less frame-to-frame consistency than larger windows.

These come from measurements on synthetic test clips; other software using the
GPU reduces what is available. If you hit a CUDA out-of-memory error, pass
`--low_vram` with a smaller `--hann_chunk` yourself.

The normal path streams video and does not intentionally hold an entire long
clip in RAM. To force low-VRAM mode yourself, add:

```
python infer.py \
  --input long_shot.mp4 \
  --output_dir out_low_vram \
  --low_vram \
  --temp_dir /path/with/free/space
```

Low-VRAM mode is exact staged inference:

- RVM still runs chronologically through the clip with continuous recurrent
  state.
- C-RADIO and MoGe features are precomputed to temporary memmaps.
- Stage 1 runs Hann windows.
- Stage 2 streams final frames.

Tradeoffs:

- Lower peak VRAM.
- More disk I/O and temporary storage.
- Usually slower.
- Use a temp directory with enough free space for feature memmaps.

Advanced memory knobs:

- `--low_vram_foundation_chunk`: number of frames per VFM precompute chunk.
- `--low_vram_enc_frame_chunk`: stage-1 encoder frame chunking.
- `--low_vram_mlp_chunk_tokens`: MLP token chunking.
- `--low_vram_swin_window_batch`: Swin/window processing chunking.
- `--low_vram_full_attn_query_chunk_tokens`: query chunking for full attention.

Use the defaults unless you are actively tuning memory behavior.

## Frame Directories

`--input` can be a video file or a directory of frames. Frame directories are
read in sorted filename order. Supported extensions are EXR, PNG, JPG, and JPEG.

```
python infer.py \
  --input /path/to/frames \
  --frame_dir_fps 24 \
  --output_dir out_frames
```

Frame directories are treated as display-coded by default. If the incoming image sequence is scene-linear RGB (e.g. for linear EXR sequences), pass:

```
--frame_dir_linear
```

Example:

```
python infer.py \
  --input /path/to/linear_exr_frames \
  --frame_dir_fps 24 \
  --frame_dir_linear \
  --output_dir out_exr
```

## Partial Clips

For quick tests, process only part of a clip:

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_test \
  --num_frames 100 \
  --start_mode middle
```

Use `--start_frame N` (0-based) to pick an exact range instead:
`[N, N + num_frames)`, or to the end when `--num_frames` is not set. It works
for videos and frame folders and overrides `--start_mode`. A
`--hint_first_frame` matte applies to the first processed frame (or the
frame given by `--hint_frame`) and
`--hint_video` is offset by the same amount. Output frames are numbered from 0;
the manifest records the source `start_frame`.

`--start_mode` choices:

- `begin`: start from the first frame.
- `middle`: take a centered segment.
- `random_middle`: choose a deterministic random middle segment using `--seed`.

## Input Color Handling

The runtime does not inspect or convert color metadata. It uses a simple,
explicit input contract:

- Normal video files are decoded with OpenCV/ffmpeg into RGB values in `[0, 1]`
  and treated as display-coded sRGB/Rec.709-like footage.
- PNG/JPG frame directories are treated the same way: display-coded RGB in
  `[0, 1]`.
- Frame directories are also treated as display-coded by default.
- If frames are already scene-linear RGB, pass `--frame_dir_linear`.

For display-coded inputs, the runtime converts RGB to an internal scene-linear
working value with the package gamma function, then applies the model's signed
asinh HDR encoding. Model outputs are decoded back through the inverse path for
video previews.

For `--frame_dir_linear`, the incoming RGB values are passed as scene-linear
values directly into the model's signed asinh encoding. This is the path to use
for unclipped linear image sequence workflows (e.g. EXR sequences).

The foundation models are different: C-RADIO, MoGe, and RVM receive SDR-style
RGB proxies because those models expect normal image-like inputs. They do not
receive unclipped HDR values.

What this runtime does not currently do:

- It does not automatically convert ACEScg, Rec.2020, LogC, S-Log, V-Log, PQ,
  HLG, or camera-raw color spaces.
- It does not use video color metadata to choose a transfer function or primary
  matrix.
- It does not preserve HDR values from ordinary encoded video containers unless
  those values have already been converted into a supported frame input path.

Practical guidance:

- For ordinary sRGB/Rec.709-looking MP4/ProRes review footage, use the video
  directly.
- For linear EXR plates, use a frame directory and pass
  `--frame_dir_linear`.
- For Log, PQ/HLG, ACEScg, Rec.2020, or other managed-color sources, convert
  upstream into either display-coded RGB for the video path or scene-linear RGB
  frames for the linear path.

## Brightness And Contrast Controls

Leave these controls at default for standard inference:

```
--linear_brightness 1.0
--linear_contrast 1.0
--linear_contrast_pivot 0.18
```

The brightness and contrast options apply an experimental linear-light adjustment
after display-coded inputs have been converted to linear light and before the
model's asinh encoding. The inverse adjustment is applied to the predicted
foreground before writing preview outputs. These controls are useful for
controlled tests, not for ordinary production use.

## Failure Behavior

The runtime intentionally does not silently switch modes. Missing weights,
missing foundation assets, missing ffmpeg, unsupported inputs, and load
mismatches raise errors instead of falling back to a different behavior.

## Common Recipes

No hint, fastest standard outputs:

```
python infer.py --input shot.mp4 --output_dir out_no_hint
```

First-frame hint with default carry:

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_frame1 \
  --hint_first_frame matte_frame_0001.png \
  --hint_quality 0.95
```

Full hint video, trusting the provided hint on every pass:

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_full_hint \
  --hint_video hint.mp4 \
  --hint_quality 0.95 \
  --no_carry_hint
```

Review render with checker and cutout:

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_review \
  --hint_first_frame matte_frame_0001.png \
  --outputs alpha fg checker cutout
```

Lower-memory 8-frame windows:

```
python infer.py \
  --input shot.mp4 \
  --output_dir out_lowmem_window \
  --hint_first_frame matte_frame_0001.png \
  --hann_chunk 8 \
  --hann_stride 4
```

## Licensing and Permissions

Use CorridorKey for whatever you'd like, including processing footage for
commercial projects. What you make with it is yours.

- You may not sell this tool, or charge for access to its code or model, and
  you may not offer it as a paid API or inference service, unless given permission by Corridor Digital.
- You may build on the code and model, but what you release must be freely
  accessible, stay under this same license, and keep the CorridorKey name.
  Donationware and pay-what-you-want are fine.
- Organizations with more than US $20 million in annual revenue need to
  purchase a seat of the CorridorKey plugin for each person using this tool.
  A seat covers both the plugin and this model and software. See
  [corridorkey.com](https://corridorkey.com).
- If you run a commercial software package and want to integrate CorridorKey,
  email contact@corridordigital.com. We're easy to work with.

The full terms are in [LICENSE](LICENSE). The license is a variation of
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) with
additional terms.

## Acknowledgements

CorridorKey builds on three foundation models. Please go show their creators
some support:

- [C-RADIO](https://github.com/NVlabs/RADIO) by NVIDIA, under the NVIDIA Open
  Model License
- [MoGe](https://github.com/microsoft/MoGe) by Microsoft, under the MIT license
- [RVM](https://github.com/google-deepmind/representations4d) by Google
  DeepMind, code under Apache 2.0 and weights under CC-BY 4.0

Details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
