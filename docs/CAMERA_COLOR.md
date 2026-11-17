# Camera colour workflow

Camera profiles are optional. The default **Legacy / existing input** retains
the existing sRGB-video and configured image-sequence workflow. Select an
explicit transfer/gamut pair for each clip in the inspector; camera metadata
does not reliably identify every logarithmic recording mode.

## Processing contract

For an explicit camera profile, the source is decoded to normalized camera RGB
code values at 16-bit precision for video, or at the original image precision
for frame folders. An analytic transfer function converts those values to
camera-linear RGB. An RGB matrix then converts the primaries to linear Rec.709.
This is the model's working gamut, not a display Rec.709 rendering transform.
The existing signed-asinh model encoding preserves negative values and HDR
highlights. Only foundation-model proxies and display previews are limited to
SDR sRGB. No sampled camera LUT is used.

### Preview and output mapping (experimental OpenDRT integration)

**Display mapping → Preset** offers the original **OpenDRT 1.1.0** Look presets:
Base, Standard, Arriba, Sylvan, Colorful, Aery, Dystopic and Umbra, plus **Legacy
clip** for the previous display conversion. The choice is saved between sessions. Base is the
default and disables most preferential colour adjustments; it is not claimed
to be identical to DaVinci CST or completely appearance-neutral. Standard uses
the author's hue/purity adjustments. Disable **View transform** to see camera
code values without the camera decode or mapping.

Input preview: camera codes → analytic camera decode → signed linear Rec.709
→ OpenDRT → display-linear Rec.709 → IEC sRGB. Display mapping can also be
applied to working-RGB video exports before clipping or quantization. It never
changes EXR pixels: working-RGB EXR remains scene-linear HDR. No OpenDRT is
applied to the model input or its foundation proxies. The model's original
signed-asinh HDR contract stays unchanged.

**Apply to output** selects the scope:

- **SDR video + checker** (GUI default): maps processed working-RGB videos and
  video checker previews. Foreground/cutout EXRs always keep scene-linear HDR
  values, even when this option is selected.
- **Preview only**: leaves exported pixels on the previous conversion path.

Alpha is never mapped. **Processed · camera profile** converts model predictions
back into the camera gamut/log. **Original RGB + new alpha** preserves decoded
source RGB values in EXR, without camera re-encoding, despill, or display mapping.
This preserves decoded pixel values, not the compressed source bitstream or its
container. Video source-colour output is re-encoded, clipped/quantized as needed,
and lossy. Checker previews may be mapped when written as video; EXR checkers
remain unmapped.
OpenDRT cannot be analytically undone to reconstruct original camera exposure.
The checker is composed after mapping the foreground, in display-linear light,
so its background and transparency are not put through a second tone curve.

The original pinned DCTL is compiled directly with a small CPU adapter. All look
presets use upstream's 100-nit **sRGB Display** setting, retaining each look's
creative-white and tone choices. Upstream's display encoding is power 2.2; the
adapter removes that encoding with **2.2** to obtain display-linear RGB. The app
then uses its existing IEC sRGB transfer for video and GUI. This preserves the
intended linear display appearance without
mislabeling power-2.2 code values as IEC sRGB. The JSON records each output's
preset, whether mapping was baked, and its scene/display/source interpretation.
Output previews honor that saved interpretation and never tone-map baked RGB
again. Saved source-profile or HDR working outputs receive the recorded mapping
only for viewing.

CLI scripts retain legacy rendering by default. Select, for example,
`--display_mapping opendrt_base --mapping_output sdr` to map working RGB video
outputs. The legacy API value `all` is normalized to `sdr`; the CLI and GUI do
not offer it. EXR is never display-mapped. The GUI enables the selected mapping
for clips with explicit camera profiles.

Build the local CPU adapter with `venv/bin/python scripts/build_opendrt.py` on
Linux, or the environment's Python on Apple Silicon with Xcode Command Line
Tools. The setup/package scripts include this step. Missing or stale native
libraries produce an explicit error; **Legacy clip** remains available.

OpenDRT and its CPU adapter retain **GPLv3**, with the original source and license
under `third_party/opendrt/`. This experimental integration is submitted for
upstream review; compatibility with CorridorKey's separate restrictive license
remains unresolved. Maintainers need to resolve the licensing requirements
before merging or releasing combined packages. Neither this contribution nor
separating files or dynamic loading is claimed to resolve that issue.

Before rendering camera-profile video or original-RGB outputs, a decode-only
pass counts the frames FFmpeg actually returns. MP4 edit lists can make the
container's sample count larger than the playable frame count. The decoded
count determines processing ranges and buffers; reported FPS is unchanged.
Decoder errors still stop processing instead of silently truncating a render.

**Input range** controls the video decoder's transport levels. Auto follows
container metadata; Full and Legal override that interpretation for incorrectly
labelled sources. It does not apply a second legal-range expansion after the
log curve. The transfer functions expect the manufacturer's normalized camera
codes. YCbCr matrix decoding is separate from camera gamut conversion.
The decoder relies on the stream's matrix metadata or FFmpeg defaults; selecting
a camera gamut does not repair missing or incorrect YCbCr matrix tags. In
particular, Apple Log 2 YCbCr recordings require their specified BT.2020
non-constant-luminance matrix to be tagged correctly.

## Output choices

- **Processed working colour** keeps the existing output convention: display
  previews in sRGB, EXR in linear Rec.709 primaries, and a shared video RGB
  encoding choice for Foreground and Cutout.
- **Processed camera colour** transforms predicted foreground back through the
  inverse gamut matrix and the selected camera's encoding function. Despill
  modifies the foreground before this conversion. This is not restoration of
  RGB altered by inference or despill.
- **Original RGB + new alpha** takes native-resolution decoded source RGB and
  attaches the predicted matte. RGB bypasses model reconstruction, despill,
  camera re-encoding, and display mapping. This preserves decoded pixel values,
  not the compressed source bitstream.
  Transparent pixels can retain background colour; this mode is useful when
  the original plate must retain its colour for compositing downstream.
  EXR output automatically uses 32-bit float pixels, including for Legacy inputs,
  so adjacent decoded 16-bit source codes remain distinct. Video output keeps the
  source colour encoding but clips values to [0, 1], quantizes them and applies
  lossy compression. Choose float EXR when exact decoded RGB values matter.

Foreground and Cutout share exactly the same processed RGB and selected despill;
Cutout additionally carries straight alpha. Despill is computed once in working
linear light before output encoding. Set it to zero for the unmodified model
foreground. Original RGB mode bypasses despill entirely. Separate lossy video
encoders can introduce small differences between decoded FG and Cutout files.
The video RGB encoding control applies to both outputs (`--video_rgb_linear`,
with `--cutout_linear` retained as a compatibility alias); Alpha remains linear,
and Checker is always sRGB when saved as video. Without mapping, video checker
compositing uses the same range-limited foreground as the exported video.

**Result format** offers ProRes 4444 MOV, EXR, or the existing mixed video mode
(H.264 for RGB/matte and ProRes 4444 for Cutout). ProRes Cutout carries straight
alpha; Foreground and Alpha are separate RGB/matte files. **Checker preview**
defaults to H.264 MP4 independently of the result format, so an EXR master does
not force a second EXR sequence just for review. Select **Same as result** to
write the checker in the master format instead. In the CLI, use
`--output_format prores` and/or `--preview_format video`; the CLI preview default
is `match` to preserve existing scripts.

Original/source output from Legacy scene-linear image sequences still requires
EXR. Use processed working colour for display-encoded video from these plates.

Alpha remains straight and linear. It is never logarithmically encoded.
Checker previews are display previews, not camera-log deliverables.

Float EXR is the fidelity option for source-colour outputs. Half EXR and video
encoding reduce precision; ProRes is lossy. Source-colour EXR is explicitly
encoded in the selected camera profile, unlike the default linear EXR output.
The colour sidecar in the output root records each output's relative path,
interpretation, frame count and FPS. Keep it with the outputs so the viewer uses
their saved profiles, even after the clip's current selection changes. Set the
same input colour space explicitly when importing source-colour outputs into
another app.

New results are ordinary files directly inside `out_<clip>`, such as
`clip_cutout.mov` and `clip_checker.mp4`. EXR frames are one level below, in
`clip_alpha_exr/`, `clip_fg_exr/` or `clip_cutout_exr/`. No symbolic or hard links
are created, and new runs do not accumulate hidden completed generations.
Individual movies and EXR folders can be copied normally. Checker names no longer
include the despill amount. Render settings are kept per output in the existing
`clip_color.json`, instead of writing a separate `settings.txt`; subset renders
retain the settings of outputs that were not rerendered.

A run first writes to a temporary hidden staging directory. Under an output lock,
publication temporarily backs up replaced outputs, installs the finished files,
and updates the JSON. The backup and journal are removed after completion.
Cancelled or failed work preserves the last committed result; a journal recovers
an interrupted publication on the next read or render. This protects against
process interruption, not all filesystem or power-loss failures. External apps
should open outputs after rendering finishes: replacing several ordinary paths
is not an atomic operation for programs that do not use this lock.

Rerendering only Alpha keeps the last completed Cutout and its own profile/FPS.
The app checks per-output revisions to avoid previewing replaced files with old
metadata. Existing user files outside the previous manifest are never overwritten.
Historical `renders/` and `.corridorkey-renders/` outputs remain readable and are
not automatically deleted; rerendered outputs use the new flat layout.
The empty hidden `.corridorkey.lock` is used for concurrent-write protection.
Interrupted inference may leave hidden `.staging/` folders without a publication
journal. New stages hold a process lease: the next read or render reclaims them
after that process exits, while active renders remain untouched. Old stages
without a lease are retained because their ownership cannot be established.
Incomplete renders are never presented as completed results.

New desktop output folders include a stable source identifier, so two files named
`shot.mov` or `shot.mov` and `shot.mp4` cannot overwrite each other's results.
Older flat output folders remain readable. The CLI keeps the exact supplied
`--output_dir`, but requires an empty directory or one already owned by the same
source; choose a new directory for an older unowned render.

## Profiles and references

Profiles pair a specific transfer function with a specific gamut. A brand name
alone is not sufficient. Curves are evaluated with the analytic functions in
[Colour 0.4.6](https://github.com/colour-science/colour/tree/v0.4.6), with explicit
parameters, or directly from the manufacturer's published equations.

| Family | Defined profiles | Reference |
| --- | --- | --- |
| ARRI | LogC3 EI800 / ARRI Wide Gamut 3; LogC4 / ARRI Wide Gamut 4 | [LogC3 VFX specification](https://www.arri.com/resource/blob/31918/66f56e6abb6e5b6553929edf9aa7483e/2017-03-alexa-logc-curve-in-vfx-data.pdf), [LogC4 specification](https://www.arri.com/resource/blob/278790/f3318e8c9c65617d8c5ca3f8b3e32051/2023-05-arri-logc4-specification-data.pdf) |
| RED | Log3G10 / REDWideGamutRGB | [Colour reference implementation](https://colour.readthedocs.io/en/v0.4.6/generated/colour.models.log_encoding_Log3G10.html) |
| Blackmagic Design | Film Gen 5 / Blackmagic Wide Gamut | [Colour reference implementation](https://colour.readthedocs.io/en/v0.4.6/generated/colour.models.oetf_BlackmagicFilmGeneration5.html) |
| Sony | S-Log3 / S-Gamut3; S-Log3 / S-Gamut3.Cine | [Sony equations](https://pro.sony/s3/cms-static-content/uploadfile/06/1237494271406.pdf), [Sony gamut data](https://pro.sony/s3/2019/01/24031021/4461641181.pdf) |
| Canon | Canon Log 2 / Cinema Gamut; Canon Log 3 / Cinema Gamut | [Colour reference implementation](https://colour.readthedocs.io/en/v0.4.6/generated/colour.models.log_encoding_CanonLog2.html) |
| Fujifilm | F-Log / F-Gamut; F-Log2 / F-Gamut; F-Log2 C / F-Gamut C | [Fujifilm F-Log2 C specification](https://dl.fujifilm-x.com/technical-data/F-Log2C_DataSheet_E_Ver.1.0.pdf) |
| Apple | Apple Log / BT.2020; Apple Log 2 / Apple Wide Gamut | [Apple Log profile](https://developer.apple.com/documentation/avfoundation/avcapturecolorspace/applelog), [Apple Log 2 white paper copy](https://github.com/thatcherfreeman/aces-transforms/blob/master/specs/Apple%20Log%202%20White%20Pper.pdf) |
| Samsung | Samsung Log / BT.2020 | [Samsung developer specifications](https://developer.samsung.com/mobile/samsung-log-video.html), [2025 white paper copy](https://github.com/thatcherfreeman/aces-transforms/blob/master/specs/Samsung%2BLog%2BWhite%2BPaper_En.pdf) |
| Panasonic | V-Log / V-Gamut | [Colour reference implementation](https://colour.readthedocs.io/en/v0.4.6/generated/colour.models.log_encoding_VLog.html) |
| DJI | D-Log / D-Gamut | [DJI white paper](https://assets.ctfassets.net/et769tc4wc1v/5FsWboWAvO3VNfIUzvWCFa/e852902687ccfbcd418979ee625a1324/D-Log_D-Gamut_Whitepaper.pdf) |

LogC3 EI800 is an explicitly chosen exposure index, not a substitute for every
LogC3 recording. DJI D-Log uses the published baseline curve; the vendor
specification describes additional exposure-index behaviour. **D-Log M is a
different profile and is not an alias for D-Log.** No approximate D-Log M curve
is provided. Apple Log 2 uses the same transfer as Apple Log with different
primaries. The published toe floors in Apple and Samsung curves remain in
place; reversibility only holds within the specified invertible domains.

Camera profiles describe already decoded RGB. RAW development remains the
responsibility of a suitable decoder/application. The known variable-ACT
DNxHR limitation also remains a decoder limitation; changing the selected
colour profile cannot repair those corrupt decoded frames. Export a supported
intermediate from Resolve first.

The first implementation applies camera selection in the standalone queue.
OFX receives pixels in Resolve's current pipeline colour space, which can
already include camera transforms. Configure the Resolve colour pipeline and
the plugin's input transfer consistently to avoid applying a transform twice.

## CLI example

For an ARRI LogC4 plate, save original decoded camera RGB with the inferred
matte in float EXR:

```sh
python infer.py --input plate.mov --output_dir keyed \
  --input_color_space arri_logc4_awg4 --color_output source_rgb \
  --outputs cutout --output_format exr --exr_dtype float
```

Use `--color_output processed_source` for reconstructed/despilled foreground
returned to the selected camera encoding. Default `processed_working` keeps
the established display-video/linear-EXR convention. `--input_range full` or
`--input_range legal` can override incorrect transport-level metadata.
