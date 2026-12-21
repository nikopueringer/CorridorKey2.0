---
license: other
license_name: corridor-key-licence-2.0
license_link: LICENSE
base_model: nikopueringer/CorridorKey2.0
pipeline_tag: image-segmentation
tags:
  - video-matting
  - green-screen
  - blue-screen
  - chroma-key
  - despill
  - relighting
  - vfx
---

# CorridorKey 2.0 Despill & Respill: CK2, 1024

CorridorKey 2.0, fine-tuned to key, despill and relight screen spill in a single pass. It works on frames at
1024 × 1024 and is the default model of the [CorridorKey 2.0: Despill & Respill](https://github.com/davvoj/CorridorKeyDespill)
fork for footage up to 1024 × 1024. Larger footage gets
[ck2-2048](https://huggingface.co/davvoj/CorridorKeyDespill-ck2-2048) unless you ask for this one.

This is a community fork. It is not made or endorsed by Corridor Digital. The original CorridorKey 2.0 is at
[nikopueringer/CorridorKey2.0](https://huggingface.co/nikopueringer/CorridorKey2.0).

## What it gives

For every frame, one pass gives:

- **alpha**, the matte;
- **A**, the despilled foreground: the screen's spill turned neutral;
- **N**, the foreground with the screen's light removed;
- **G**, the foreground with the screen's light turned neutral grey.

Any other colour for the spill light is then a formula in scene-linear light, with no second pass:

    FG(m) = N + m · (G − N)

where `m` is the new light in linear RGB, relative to the screen's brightness (`m = 0` gives N,
`m = (1, 1, 1)` gives G). The matte is the same for every colour.

## How to use

```
git clone https://github.com/davvoj/CorridorKeyDespill
cd CorridorKeyDespill
pip install -r requirements.txt hf_xet imageio-ffmpeg   # after installing CUDA PyTorch, see the GitHub README
python scripts/download_weights.py --fork_models ck2-1024   # this model, CorridorKey 2.0's files and its foundation models
python infer.py --input small_shot.mp4 --output_dir out --respill auto black ff8800
python infer.py --input shot_1080p.mp4 --output_dir out --size 1024     # this model on larger footage
```

For footage up to 1024 × 1024 the fork picks this model by itself; `--size 1024` or `--model ck2-1024` picks it
for any footage. Keep the file's name: the fork looks for it in `weights/` under that name and checks it before
loading.

- `--respill` takes any number of colours, all from the same pass: `auto` (A), `black` (N), `grey` (G), a hex
  colour with an optional strength (`ff8800@0.5`), a light in linear RGB (`1,0.25,0.1`) or
  `hsk:hue,saturation,strength`.
- `--save_parts` also saves N, G and the matte, so `recolor.py` can make more colours later without running the
  model again.
- Hints, `--fit`, low-VRAM mode and every other option are described in the GitHub README.

## Files

| File | Contents |
|---|---|
| `ck2-1024.safetensors` | the model's weights (2.7 GB) |
| `LICENSE` | the Corridor Key Licence 2.0 |

```
sha256  45d503b698616010f43f7aeb174d7966112bd9dad76c0b6ba7e87c38ef941906  ck2-1024.safetensors
```

The weights file holds weights only, no code.

## About the model

- **Network:** CorridorKey 2.0's network, with extra outputs for the respill (N and G).
- **Training:** fine-tuned from Corridor Digital's CorridorKey 2.0 weights at 1024 × 1024.
- **Frame size:** the fork resizes each frame to 1024 × 1024 for the model and resizes the results back
  (`--fit square`, the default). `--fit native` keeps the frame's own size.
- **Hints:** it works without a hint. It also takes an automatic colour key, your matte for the first frame, or
  your matte for every frame.
- **Colour:** scene-linear in and out; HDR values above 1 are kept.

## Which model to choose

Use CorridorKey 2: this model for small footage, `ck2-2048` for larger footage. It makes cleaner mattes than
GreenFormer, most of all on real footage and difficult shots:

- it often removes the studio around the screen (walls, ceiling, a green-lit set), which GreenFormer tends to keep
  or leave half-transparent;
- it keeps the colour of screen-coloured props, such as a green cup, where GreenFormer removes it;
- it keeps HDR values above 1, works without any hint, and its matte is steadier from frame to frame.

| Model | Use it for |
|---|---|
| [ck2-2048](https://huggingface.co/davvoj/CorridorKeyDespill-ck2-2048) | footage with a side over 1024 px |
| **ck2-1024** (this one) | footage up to 1024 × 1024 |
| [gf-2048](https://huggingface.co/davvoj/CorridorKeyDespill-gf-2048), [gf-1024](https://huggingface.co/davvoj/CorridorKeyDespill-gf-1024) | GreenFormer, kept for experiments |

## Requirements

- An NVIDIA GPU and CUDA PyTorch, as for CorridorKey 2.0.
- GPU memory: no more than CorridorKey 2.0 needs; `--low_vram` works as in CorridorKey 2.0.
- `ffmpeg` only for video output; the `imageio-ffmpeg` package installed above provides it.

## Limitations

- On larger footage it loses fine detail, because it sees every frame at 1024 × 1024. The fork uses the 2048 model
  for such footage unless you ask for this one.
- Respill colours tend to come out somewhat fainter than requested rather than stronger: the model takes a
  conservative approach, to stay closer to realistic light.
- It was trained on lights of moderate strength. For stronger colours the fork warns and tells you the strongest
  setting the model was trained for; saturated colours such as pure red or pure blue go beyond it already at
  strength 1.
- In wide studio shots, the model also tries to remove the background beyond the coloured screen, such as walls and
  ceiling, and usually does it well; equipment such as light stands and rigging is kept as foreground on purpose.
  The default, no hint, and the automatic colour key (`--hint key`) give nearly the same matte there; a rough matte
  of the subject (`--hint video`) tells the model what to leave out.

## Bugs and suggestions

Report problems in the fork's [GitHub issues](https://github.com/davvoj/CorridorKeyDespill/issues), not
CorridorKey 2.0's: Corridor Digital does not maintain this fork. The [bug report form](https://github.com/davvoj/CorridorKeyDespill/issues/new?template=bug_report.yml)
asks for the command, the console output and your GPU, and takes a short piece of the footage. For a suggestion,
[open a blank issue](https://github.com/davvoj/CorridorKeyDespill/issues/new).

## Training data

- Corridor Digital's public [CorridorKeyDataset](https://huggingface.co/datasets/nikopueringer/CorridorKeyDataset).
- Synthetic 3D scenes rendered for this fork in front of green, blue and other screen colours. Each scene is also
  rendered with the screen's light removed, with it turned neutral grey, and in parts from which any light colour
  follows; these give the targets for the despilled and relit foregrounds.

The synthetic scenes include these 3D models, published under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which asks for credit. They were rendered into new
scenes; the models themselves are not part of these weights.

From [Sketchfab](https://sketchfab.com):

- ["1989 Chevrolet Suburban"](https://sketchfab.com/3d-models/1989-chevrolet-suburban-44bdb8317f0840b3bc858e606f86db6b) by [Randomness](https://sketchfab.com/jvfrhrbf9435793)
- ["AR-15-CUSTOM"](https://sketchfab.com/3d-models/ar-15-custom-0aa1594655ad4865b2ef342a03995f6b) by [Diamonddogkz](https://sketchfab.com/Diamonddogkz)
- ["Close Helmet"](https://sketchfab.com/3d-models/close-helmet-83c36d2cebd94939adbb0982fe547f5f) by [Killy](https://sketchfab.com/lanternlit)
- ["G17 9mm Pistol"](https://sketchfab.com/3d-models/g17-9mm-pistol-b4136758508c486cadcd96c74d7882b8) by [3dvachevsky](https://sketchfab.com/3dvachevsky)
- ["Medieval Longsword — Realistic Game-Ready Asset"](https://sketchfab.com/3d-models/medieval-longsword-realistic-game-ready-asset-e249d41c42e7488fb50b4fbce608870a) by [mbvisuals1](https://sketchfab.com/mbvisuals1)
- ["Motorcycle Helmet"](https://sketchfab.com/3d-models/motorcycle-helmet-dc3894945d474407bbd7a95553acdd31) by [XQCAD](https://sketchfab.com/XQCAD)
- ["Pistol 9mm - semi auto"](https://sketchfab.com/3d-models/pistol-9mm-semi-auto-7d363c3cf2f74a9a9fb0cab9874898eb) by [Hitansh 3D](https://sketchfab.com/Hitansh_3DArtist)
- ["Street Rider Helmet – SMK Style"](https://sketchfab.com/3d-models/street-rider-helmet-smk-style-a2e5ceb7492242e0a021bb529e0a60f7) by [sevai](https://sketchfab.com/sevai)
- ["The Parade Armour of King Erik XIV of Sweden"](https://sketchfab.com/3d-models/the-parade-armour-of-king-erik-xiv-of-sweden-bd189bba7d9e4924b12826a6d68200d9) by [The Royal Armoury (Livrustkammaren)](https://sketchfab.com/TheRoyalArmoury)
- ["The Parade Shield of King Erik XIV of Sweden"](https://sketchfab.com/3d-models/the-parade-shield-of-king-erik-xiv-of-sweden-ef735474305b4d3593c9d47ebd823f13) by [The Royal Armoury (Livrustkammaren)](https://sketchfab.com/TheRoyalArmoury)
- ["Vintage Pickup Truck"](https://sketchfab.com/3d-models/vintage-pickup-truck-a8236365c20f4574bcba177343ccadc8) by [CharlesNG](https://sketchfab.com/CharlesNG)

From the Khronos [glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets):

- [CommercialRefrigerator](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CommercialRefrigerator) by Darmstadt Graphics Group GmbH, based on "Commercial Fridge" by Sean Thomas (CC BY 4.0)
- [GlassBrokenWindow](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/GlassBrokenWindow) by Wayfair LLC, Eric Chadwick
- [GlassHurricaneCandleHolder](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/GlassHurricaneCandleHolder) by Wayfair LLC, Eric Chadwick

## License

These weights are a derivative of CorridorKey 2.0 and are released under the same licence, the Corridor Key
Licence 2.0. Its terms, as summarised by Corridor Digital in the CorridorKey 2.0 README:

> Use CorridorKey for whatever you'd like, including processing footage for commercial projects. What you make with
> it is yours.
>
> - You may not sell this tool, or charge for access to its code or model, and you may not offer it as a paid API or
>   inference service, unless given permission by Corridor Digital.
> - You may build on the code and model, but what you release must be freely accessible, stay under this same
>   license, and keep the CorridorKey name. Donationware and pay-what-you-want are fine.
> - Organizations with more than US $20 million in annual revenue need to purchase a seat of the CorridorKey plugin
>   for each person using this tool. A seat covers both the plugin and this model and software. See
>   [corridorkey.com](https://corridorkey.com).
> - If you run a commercial software package and want to integrate CorridorKey, email contact@corridordigital.com.
>   We're easy to work with.

The full terms are in [LICENSE](LICENSE), a variation of
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) with additional terms.

The three foundation models are not included here. The fork's `scripts/download_weights.py` fetches them from their
publishers, under their own licences:

| Model | Publisher | License |
|---|---|---|
| [C-RADIOv4-SO400M](https://huggingface.co/nvidia/C-RADIOv4-SO400M) | NVIDIA | NVIDIA Open Model License |
| [MoGe-2 ViT-B](https://huggingface.co/Ruicheng/moge-2-vitb-normal) | Microsoft | MIT |
| [RVM small](https://github.com/google-deepmind/representations4d) | Google DeepMind | CC-BY 4.0 |

## Credits

- [CorridorKey 2.0](https://github.com/nikopueringer/CorridorKey2.0) by Corridor Digital. The CorridorKey 2.0 model
  was designed and trained by Zachary Harris, in direct collaboration with Niko and Corridor Digital. This model is
  fine-tuned from its weights.
- The foundation models above, by NVIDIA, Microsoft and Google DeepMind.

## Support

This model and the fork's code are free and will stay free. If they are useful to you, you can support this work
with a tip on Ko-fi. Tipping is optional and unlocks nothing: everything is available to everyone. Tips go to the fork's
author, not to Corridor Digital.

<a href="https://ko-fi.com/davvoj"><img src="https://storage.ko-fi.com/cdn/kofi2.png?v=3" height="36" alt="Buy me a coffee on Ko-fi"></a>

Liking this model here on Hugging Face, starring the repository on
[GitHub](https://github.com/davvoj/CorridorKeyDespill) or sharing the results you get with it would also be hugely
appreciated: all of these help more people find the project.
