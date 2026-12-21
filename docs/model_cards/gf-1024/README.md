---
license: other
license_name: corridor-key-licence-2.0
license_link: LICENSE
base_model: nikopueringer/CorridorKey_v1.0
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

# CorridorKey 2.0 Despill & Respill: GreenFormer, 1024

GreenFormer, the network of the original CorridorKey, trained to key, despill and relight screen spill in a single
pass, on frames at 1024 × 1024. It runs in the
[CorridorKey 2.0: Despill & Respill](https://github.com/davvoj/CorridorKeyDespill) fork, which keeps it for
experiments. For real work use the fork's CorridorKey 2 models,
[ck2-2048](https://huggingface.co/davvoj/CorridorKeyDespill-ck2-2048) and
[ck2-1024](https://huggingface.co/davvoj/CorridorKeyDespill-ck2-1024): they looked better in practice.

This is a community fork. It is not made or endorsed by Corridor Digital. The original CorridorKey is at
[nikopueringer/CorridorKey_v1.0](https://huggingface.co/nikopueringer/CorridorKey_v1.0).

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
hf download davvoj/CorridorKeyDespill-gf-1024 gf-1024.safetensors --local-dir weights
python infer.py --input small_shot.mp4 --output_dir out --arch gf --respill auto grey ffa040
```

For footage up to 1024 × 1024, `--arch gf` picks this model; `--arch gf --size 1024` or `--model gf-1024`
picks it for any footage. GreenFormer does not use CorridorKey 2.0's foundation models, so it needs no other download. Keep the file's
name: the fork looks for it in `weights/` under that name and checks it before loading.

- GreenFormer needs a hint on every frame. By default the fork makes an automatic colour key of each frame and
  detects the screen colour (`--screen green`, `blue` or a hex code such as `3a6fd8` sets it). Your own matte for every frame
  works too (`--hint video FILE_OR_FOLDER`).
- `--respill` takes any number of colours, all from the same pass: `auto` (A), `black` (N), `grey` (G), a hex
  colour with an optional strength (`ff8800@0.5`), a light in linear RGB (`1,0.25,0.1`) or
  `hsk:hue,saturation,strength`.
- `--save_parts` also saves N, G and the matte, so `recolor.py` can make more colours later without running the
  model again.

## Files

| File | Contents |
|---|---|
| `gf-1024.safetensors` | the model's weights (311 MB) |
| `LICENSE` | the Corridor Key Licence 2.0 |

```
sha256  8e8d352099d2f16be40bd1088ffe22b81eb87bb1e1a77022a85eb0be278e15cc  gf-1024.safetensors
```

The weights file holds weights only, no code.

## About the model

- **Network:** GreenFormer: a Hiera image encoder, a decoder, and a full-resolution refiner.
- **Training:** fine-tuned from Corridor Digital's original CorridorKey v1.0 weights at 1024 × 1024.
- **Frame size:** the fork resizes each frame to 1024 × 1024 for the model and resizes the results back. It always
  runs at that size.
- **Hints:** it needs a hint on every frame: the automatic colour key, or your matte for every frame.
- **Frames:** it sees one frame at a time.
- **Colour:** it cannot output values above 1, so HDR highlights are not kept; the fork warns when the input has
  them.

## Which model to choose

Use CorridorKey 2 unless you are experimenting. GreenFormer looked worse in practice, both on the training data and
on the real footage it was tried on:

- it tends to keep the studio around the screen (walls, ceiling, a green-lit set) or leave it half-transparent,
  where CorridorKey 2 often removes it;
- it removes the colour of screen-coloured props, such as a green cup, which CorridorKey 2 keeps;
- it cannot keep HDR values above 1, needs a hint on every frame, and its matte is less steady from frame to frame.

It stays in the fork for experiments: working on it helped shape this fork's version of CorridorKey 2, and it may
still have strengths that have not been noticed yet.

| Model | Use it for |
|---|---|
| [ck2-2048](https://huggingface.co/davvoj/CorridorKeyDespill-ck2-2048) | footage with a side over 1024 px |
| [ck2-1024](https://huggingface.co/davvoj/CorridorKeyDespill-ck2-1024) | footage up to 1024 × 1024 |
| [gf-2048](https://huggingface.co/davvoj/CorridorKeyDespill-gf-2048), **gf-1024** (this one) | GreenFormer, kept for experiments |

## Requirements

- An NVIDIA GPU and CUDA PyTorch.
- GPU memory: about 3 GB. GreenFormer has no low-VRAM mode.
- `ffmpeg` only for video output; the `imageio-ffmpeg` package installed above provides it.

## Limitations

- On larger footage it loses fine detail, because it sees every frame at 1024 × 1024.
- Respill colours tend to come out somewhat fainter than requested rather than stronger: the model takes a
  conservative approach, to stay closer to realistic light.
- It was trained on lights of moderate strength. For stronger colours the fork warns and tells you the strongest
  setting the model was trained for; saturated colours such as pure red or pure blue go beyond it already at
  strength 1.
- The automatic colour key treats everything that is not screen-coloured as the subject, so in wide studio shots
  light stands and rigging come out as foreground. Give a rough matte of the subject with `--hint video` there.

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

These weights are released under the Corridor Key Licence 2.0, the licence of CorridorKey 2.0 and of this fork.
Its terms, as summarised by Corridor Digital in the CorridorKey 2.0 README:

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

The image encoder was originally initialised from Meta's [Hiera](https://github.com/facebookresearch/hiera)
weights, which are released under
[Creative Commons Attribution-NonCommercial 4.0](https://github.com/facebookresearch/hiera/blob/main/LICENSE.models);
Hiera's code and [timm](https://github.com/huggingface/pytorch-image-models) are under the Apache License 2.0.

## Credits

- The original [CorridorKey](https://github.com/nikopueringer/CorridorKey) by Corridor Digital: GreenFormer is its
  network, and these weights are fine-tuned from its
  [v1.0 weights](https://huggingface.co/nikopueringer/CorridorKey_v1.0).
- Hiera by Meta, through timm.

## Support

This model and the fork's code are free and will stay free. If they are useful to you, you can support this work
with a tip on Ko-fi. Tipping is optional and unlocks nothing: everything is available to everyone. Tips go to the fork's
author, not to Corridor Digital.

<a href="https://ko-fi.com/davvoj"><img src="https://storage.ko-fi.com/cdn/kofi2.png?v=3" height="36" alt="Buy me a coffee on Ko-fi"></a>

Liking this model here on Hugging Face, starring the repository on
[GitHub](https://github.com/davvoj/CorridorKeyDespill) or sharing the results you get with it would also be hugely
appreciated: all of these help more people find the project.
