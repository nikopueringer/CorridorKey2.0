<p align="center">
  <img src="docs/logo.gif" width="300" alt="The CorridorKey mark on a green screen; a diagonal wipe keys it out and removes the green spill">
</p>

# CorridorKey 2.0: Despill & Respill

This fork of [CorridorKey 2.0](https://github.com/nikopueringer/CorridorKey2.0) runs models that key, despill and
relight the spill in a single pass. For every frame one network pass gives:

- **alpha**, the matte;
- **A**, the despilled foreground: the screen's spill turned neutral;
- **N**, the foreground with the screen's light removed;
- **G**, the foreground with the screen's light turned neutral grey.

Any respill colour is then a formula, in scene-linear light:

    FG(m) = N + m · (G − N)

where `m` is the new light in linear RGB, relative to the screen's brightness (`m = 0` is N, `m = (1, 1, 1)` is G).
Every colour therefore comes from the same pass, at almost no extra cost, and the matte never depends on the colour.

![A green-screen shot of an arm holding up a blue shirt, and what one pass of the default model gives for it: the matte, a classic despill for comparison, the despilled foreground (A), the foreground with the screen's light removed (N) and turned grey (G), and relit orange (ff8800)](docs/one_pass_every_colour.png)

<sub>Footage: "Sheen", one of Hollywood Camera Work's
[free green screen plates](https://www.hollywoodcamerawork.com/green-screen-plates.html).</sub>

The fork runs two networks: CorridorKey 2 (CK2, the default) and GreenFormer. [Models](#models) lists them and says
which to use.

It is based on upstream commit `485f5e9`. Everything upstream does still works with the stock weights
(`--model stock`); see [upstream's documentation](#upstreams-documentation).

## Setup

Like upstream, the fork needs an NVIDIA GPU and a Python environment with a CUDA build of PyTorch.
The default model needs a GPU with at least 6 GB of memory. With more memory it looks at more frames at once (8 on an
8 GB card, 24 on 16 GB), which keeps the matte steadier from frame to frame; the fork picks these settings by itself.
Installing the requirements also needs [Git](https://git-scm.com), because one of them is fetched from GitHub. The
commands below create the environment (`requirements.txt` is upstream's, unchanged).

`ffmpeg` is needed only for video output: EXR output works without it, and video files are read without it. The
`imageio-ffmpeg` package in the commands below puts one inside the Python environment, and the fork finds it there
(also when the venv is not activated). An ffmpeg on the system PATH is used first; `--ffmpeg_bin` picks a specific one.

```
python -m venv venv
source venv/bin/activate                    # Windows: venv\Scripts\activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt hf_xet imageio-ffmpeg
python scripts/download_weights.py
```

`download_weights.py` fetches the fork's four models from Hugging Face into `weights/` (6.1 GB; one repository each,
[davvoj/CorridorKeyDespill-ck2-2048](https://huggingface.co/davvoj/CorridorKeyDespill-ck2-2048) and so on), then the
stock weights and the three foundation models (about 5 GB). It checks each of the fork's models against its checksum
in `models.json`, and skips what is already there. `--fork_models ck2-2048 ck2-1024` fetches only the models named, and
`--skip_fork` none of them. `hf_xet` only makes the Hugging Face downloads faster.

The fork is tested with torch 2.9.1, the version upstream uses and the commands above install. Newer torch versions
should work too: upstream fails on them, and the fork includes a fix.

## Quick start

```
python infer.py --input shot.mp4 --output_dir out --respill auto black ff8800 --outputs alpha fg cutout --output_format exr
```

The fork's examples are one line each, so they run in any shell. Upstream's README breaks its examples over several
lines with `\`, which Windows' cmd and PowerShell do not understand: on Windows, join them into one line.

From one network pass, this writes:

- the matte: `shot_alpha_exr`;
- for `auto`, the despilled foreground (`shot_fg_exr`) and the cutout, the same foreground with the matte as its
  transparency, ready to put over a new background (`shot_cutout_exr`);
- the same two for each respill colour, here `black` and `ff8800` (orange): `shot_fg_black_exr`,
  `shot_cutout_black_exr`, `shot_fg_ff8800_exr`, `shot_cutout_ff8800_exr`.

The guided launcher (`CorridorKey_DRAG_CLIPS_HERE.sh` / `.bat`, or `python run_interactive.py <clip>`) asks for the
model, fit, colours and hint first, then upstream's questions, plus the output format: video previews (upstream's
default) or EXR sequences (scene-linear, keeps HDR values above 1; half or full float). Its default model is
"CorridorKey 2, size chosen per clip": in a batch folder each clip gets the 1024 or 2048 model by its own size. When
an earlier run saved the N / G parts, it offers new colours from them first, without the network (see
[below](#--save_parts-and-recolorpy)).

## Controls

### `--fit square` or `--fit native`

How a frame is shaped for the network.

- `square`: the frame is resized to the square the model was trained at (1024 × 1024 or 2048 × 2048), and every
  output is resized back to the frame's own size. This is how the models were trained.
- `native`: the frame keeps its own size and shape, as in upstream. CK2 only.

`square` is the default for the CK2 models, because it gave cleaner mattes on real footage. GreenFormer always runs
at its square size, so it refuses `--fit native`. The stock weights always run at the frame's own size, as in
upstream.

```
python infer.py --input shot.mp4 --output_dir out --arch ck2 --size 1024 --fit square
python infer.py --input shot.mp4 --output_dir out --fit native
```

### `--hint none | key | first-frame | video`

The alpha hint tells the model what the subject is.

| `--hint` | What the model gets | CK2 trust (`--hint_quality`) | GreenFormer |
|---|---|---|---|
| `none` | nothing: the model picks the subject | - | refused: it needs a hint on every frame |
| `key` | an automatic colour key of every frame (screen colour from `--screen`, detected by default) | 0.5 | the default |
| `first-frame` | your matte for frame 1 (`--hint_first_frame FILE`) | 0.95 | refused: it works frame by frame |
| `video` | your matte for every frame (`--hint_video FILE_OR_FOLDER`) | 0.75 | yes |

`--hint` defaults to `none` for CK2 and `key` for GreenFormer. Upstream's `--hint_first_frame` / `--hint_video`
alone still pick their mode. Given both, CK2 uses your matte for frame 1 and the hint video for the other frames, each
with its own trust (0.95 for frame 1, 0.75 for the rest), since a hand-made matte is usually cleaner than a hint video.
`--hint_quality` overrides the trust, for both when both are given; GreenFormer has no such input and refuses it.

**The key** (`--hint key`) is the same automatic colour key the models were trained with. It needs to know the
screen colour, because a green key marks a whole blue-screen frame as subject:

- `--screen green` or `--screen blue`;
- `--screen 3a6fd8`: a screen of that colour (an sRGB hex code);
- `--screen auto` (the default): the fork looks at a few frames across the clip, decides between green and blue, and
  prints its choice. It stops with an error if the clip is not clearly one or the other.

```
python infer.py --input bluescreen.mp4 --output_dir out --fit square --hint key --screen blue
```

The key marks everything that is not screen-coloured as subject, so in wide studio shots the walls, light stands and
rigging around the screen are part of the hint. On real footage CK2 gave nearly the same matte with the key as with no
hint, so the default (`--hint none`) works for such shots too. With either, the model also tries to remove the
background beyond the coloured screen, such as walls and ceiling, and usually does it well; equipment such as light
stands and rigging is kept as foreground on purpose. A rough matte of the subject with `--hint video` (a garbage
matte; `--hint_grow` loosens it) tells the model what to leave out.

CK2's hint carry, as in upstream, feeds the model's own matte back in as the hint for the next part of the clip. With
`--hint key` it is off, because the key is already on every frame; `--carry_hint` turns it on. It stays on for the
other modes.

**Your own matte** (`first-frame` or `video`) can be edited before use, at its own resolution:
`--hint_invert` (white must be the subject), `--hint_grow 4` / `--hint_grow -4` (grow or shrink by pixels),
`--hint_blur 2` (Gaussian blur, sigma in pixels).

```
python infer.py --input shot.mp4 --output_dir out --fit square --hint video --hint_video roto/ --hint_grow -3 --hint_blur 1.5
```

`--outputs hint` writes the hint the model got, after your edits, so you can check it.

### `--outputs`

What to write, one or more of (default `alpha fg`):

- `alpha`: the matte, a greyscale image. White is the subject, black the background, grey partly see-through
  (hair, motion blur).
- `fg`: the subject's colour, without transparency. Around the subject it holds whatever colour the model guessed,
  so it is used together with the matte.
- `cutout`: `fg` with the matte attached as its transparency (RGBA, straight colour), ready to put over a new
  background.
- `checker`: the subject over a checkerboard, to look at the key.
- `hint`: the hint the model got (see `--hint` above).

### `--respill`

One or more colours, all from the same pass:

| Value | Light |
|---|---|
| `auto` (default) | A, the despilled foreground |
| `black` | N, the screen's light removed |
| `grey` / `gray` | G, the screen's light turned neutral grey |
| `ff8800`, `ff8800@0.5` | the hue and saturation of that sRGB colour (decoded to linear first), at strength 1 or the given strength |
| `1,0.25,0.1` | the light `m` itself, linear RGB |
| `hsk:0.6,0.8,1` | hue and saturation (0 to 1) and strength |

A hex colour gives hue and saturation only: its brightness is ignored, so `ff0000` and `800000` are the same light,
and `000000` is refused (use `black`). Write hex colours without the `#`: in bash an unquoted `#` starts a comment,
and Windows' cmd keeps the quotes that would protect it, which makes the colour invalid. Strength is the light's
luminance relative to the screen's.

The models were trained on lights of moderate strength. When a colour goes beyond that, the fork warns and tells you
the strongest setting the models were trained for. Saturated colours go beyond it sooner: pure red or pure blue
already does at strength 1.

Every chosen output (`fg`, `cutout`, `checker`) is written once per colour: `auto` keeps upstream's names
(`<clip>_fg`), the others get the colour in the name (`<clip>_fg_black`, `<clip>_cutout_ff8800_s0.5`). The matte is the
same for all colours and is written once.

```
python infer.py --input shot.mp4 --output_dir out --fit square --respill auto black grey ffa040 hsk:0.6,0.8,1
```

A colour that matches the new background lights the subject's edges and reflections like that background:

![A woman in a shiny black coat, seen from behind on a green screen, then on a warm and on a cool background: each first with the despilled foreground, then with a respill colour that matches the background, which shows in the coat's reflections](docs/despill_then_relight.png)

<sub>Footage: "Embassy Shootout", one of Hollywood Camera Work's
[free green screen plates](https://www.hollywoodcamerawork.com/green-screen-plates.html).</sub>

Upstream applies its own despill (`--despill_strength`, 0.5) to `cutout` and `checker`. The fork's models are
despilled already, so it is fixed at 0 for them (a non-zero value is refused); the stock weights keep upstream's 0.5.

### `--save_parts` and `recolor.py`

`--save_parts` also writes N, G and the matte as scene-linear EXR sequences (`<clip>_parts_N_exr`,
`<clip>_parts_G_exr`, `<clip>_parts_alpha_exr`), whatever `--output_format` is. `recolor.py` then makes any colour
from them without the network, with the same file names as `infer.py`. Video outputs get the clip's frame rate from
the earlier run's `<clip>_settings.txt` (`--fps` sets another):

```
python infer.py --input shot.mp4 --output_dir out --fit square --save_parts --output_format exr --exr_dtype float
python recolor.py --parts out/shot --respill ff8800 hsk:0.6,0.8,1 --output_dir out/recolor --outputs fg cutout
```

Parts saved with `--exr_dtype float` give the same result as running the network again. The default half-float parts
are very slightly less precise.

The guided launcher does the same. Answer yes to "Also save the N / G parts" in the first run. When you drop the same
clip (or batch folder) on the launcher again, it finds the parts and offers new colours from them before anything
else. It asks only for the colours, the outputs and the format, which default to the earlier run's. The new files go
next to the earlier run's (`out_shot/shot_fg_ff8800`, ...). If you chose your own output folder, drop that folder
instead of the clip.

### Unsupported combinations

Following upstream's rule, the fork never switches modes silently: every unsupported combination stops before
anything loads, with a message saying what to do instead. For example, GreenFormer refuses `--hint none`,
`--hint first-frame`, `--fit native`, `--hint_quality`, the carry options and CK2's memory options (`--hann_chunk`,
`--low_vram`); the stock weights refuse respill colours and `--save_parts`.

## Models

| `--model` | Network | Trained at | Notes |
|---|---|---|---|
| `ck2-2048` | CorridorKey 2 + full-resolution refiner | 2048 × 2048 | the default for inputs with a side over 1024 px; the refiner also corrects the despill |
| `ck2-1024` | CorridorKey 2 | 1024 × 1024 | the default for inputs up to 1024 × 1024 |
| `gf-2048` | GreenFormer, the network of the original CorridorKey | 2048 × 2048 | `--arch gf`, inputs with a side over 1024 px |
| `gf-1024` | GreenFormer | 1024 × 1024 | `--arch gf`, inputs up to 1024 × 1024 |
| `stock` | upstream's CorridorKey 2 weights | any size | upstream's model as it is: a matte and a foreground, cleaned by upstream's own despill. It has no respill colours: `--respill` accepts only `auto`, and `--save_parts` is refused |

`--arch ck2|gf` (default `ck2`) and `--size` pick among the first four. `--size` defaults to `auto`: the fork reads
the input's dimensions and takes the 2048 model if its longer side is over 1024 pixels, the 1024 model if both sides
are at most 1024 (it prints which and why). `--size 1024` or `--size 2048` overrides that. `--model` picks any
entry of [`models.json`](models.json), the registry, and `--weights FILE` runs a weights file directly; neither
combines with `--size`.

```
python infer.py --input shot_1080p.mp4 --output_dir out                 # ck2-2048 (longer side 1920 > 1024)
python infer.py --input thumb_960x540/ --output_dir out --arch gf       # gf-1024 (both sides <= 1024)
python infer.py --input shot_1080p.mp4 --output_dir out --size 1024     # ck2-1024, chosen explicitly
```

### Which model to choose

Use CorridorKey 2, the default. It makes cleaner mattes, most of all on real footage and difficult shots:

- it often removes the studio around the screen (walls, ceiling, a green-lit set), which GreenFormer tends to keep
  or leave half-transparent;
- it keeps the colour of screen-coloured props, such as a green cup, where GreenFormer removes it;
- it keeps HDR values above 1, works without any hint, and its matte is steadier from frame to frame.

GreenFormer looked worse in practice, both on the training data and on the real footage it was tried on. It stays in
the fork for experiments: working on it helped shape this fork's version of CorridorKey 2, and it may still have
strengths that have not been noticed yet.

## Low-VRAM mode and the refiner

`ck2-2048`'s full-resolution refiner needs about 5 GB of extra GPU memory at 2048 × 2048 when it works on whole
frames. In low-VRAM mode (`--low_vram`, or when the fork picks it for a GPU with little memory) the refiner works on
each frame in strips instead. The result is the same, the model then needs no more memory than upstream's, and it
costs about a second per frame. `--low_vram_refiner_stripe_pixels` sets the strip size (0 turns strips off).

## Repeatable results

Running the same command twice gives exactly the same result, at no cost in speed or memory. Upstream's results
change slightly from run to run; `--nondeterministic` restores that behaviour.

## How colours are handled

All work happens in scene-linear light.

- Video files and PNG, JPG, TIFF and WebP frames are read as sRGB, as in upstream. EXR frames are read as
  display-coded unless you pass `--frame_dir_linear`.
- Frame folders may hold EXR, PNG, JPG, TIFF or WebP. 16-bit PNG and TIFF frames keep their full 16 bits.
- Video files are read at 8 bits per channel. For a 10-bit video, convert it to a 16-bit PNG / TIFF or EXR sequence
  first.
- CorridorKey 2 keeps HDR values above 1. GreenFormer cannot output values above 1, and the fork warns when the input
  goes above 1.
- Every foreground is straight (not premultiplied).
- `--fit square` resizes in linear light, both ways.

## Upstream's documentation

[Upstream's README](https://github.com/nikopueringer/CorridorKey2.0/blob/485f5e9ab759ead6138cc990776184b59d6ea971/README.md),
at the version this fork is based on, also covers options this README leaves out, such as the memory window
settings (`--hann_chunk`), EXR output (`--exr_dtype`), video encoding, frame folders and partial clips
(`--num_frames`).

Its commands run upstream's stock weights; in this fork add `--model stock` to get them (the fork's own additions,
such as repeatable results, stay on). Without it they run the fork's CK2 model chosen by `--size auto`, with
`--fit square`, which refuses two of upstream's options: `--despill_strength`, as its foreground is despilled
already, and `--model_scale`, which needs `--fit native`.

## Bugs and suggestions

Report problems with this fork, its models or respill in this repository's
[issues](https://github.com/davvoj/CorridorKeyDespill/issues), not upstream's: Corridor Digital does not maintain this
fork. The [bug report form](https://github.com/davvoj/CorridorKeyDespill/issues/new?template=bug_report.yml) asks for
the command, the console output, your GPU and the footage's resolution and format, and it takes a short piece of the
footage: a couple of seconds as MP4 / MOV, a few frames as PNG or JPG, or zipped EXR / TIFF frames (up to 10 MB for a
video or image, 25 MB for a zip), or a link to a larger file. Issues and their attachments are public, so attach only
footage you are free to share. For a suggestion, [open a blank issue](https://github.com/davvoj/CorridorKeyDespill/issues/new).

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

[CorridorKey 2.0](https://github.com/nikopueringer/CorridorKey2.0) is by Corridor Digital. Its model was designed
and trained by Zachary Harris, in direct collaboration with Niko and Corridor Digital.

This fork and its despill and respill models were created by David Vojáček ([davvoj](https://github.com/davvoj)). Full
credits for the models are in their [model cards](docs/model_cards/).

CorridorKey builds on three foundation models. Please go show their creators
some support:

- [C-RADIO](https://github.com/NVlabs/RADIO) by NVIDIA, under the NVIDIA Open
  Model License
- [MoGe](https://github.com/microsoft/MoGe) by Microsoft, under the MIT license
- [RVM](https://github.com/google-deepmind/representations4d) by Google
  DeepMind, code under Apache 2.0 and weights under CC-BY 4.0

The fork's GreenFormer models build on [Hiera](https://github.com/facebookresearch/hiera) by Meta, its image
encoder: code under Apache 2.0, weights under CC BY-NC 4.0.

Details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Support

This fork and its models are free and will stay free. If they are useful to you, you can support this work with a
tip on Ko-fi. Tipping is optional and unlocks nothing: everything is available to everyone. Tips go to the fork's
author, not to Corridor Digital.

<a href="https://ko-fi.com/davvoj"><img src="https://storage.ko-fi.com/cdn/kofi2.png?v=3" height="36" alt="Buy me a coffee on Ko-fi"></a>

Starring the repository on [GitHub](https://github.com/davvoj/CorridorKeyDespill) or sharing the results you get
with it would also be hugely appreciated: both help more people find the project.
