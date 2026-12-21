# Third-Party Notices

CorridorKey v2 is licensed under the Corridor Key Licence (see `LICENSE`).
It depends on the third-party components below, which are not owned by
Corridor Digital LLC and remain under their own licenses.

The three foundation models are not redistributed in this repository or in the
CorridorKey Hugging Face repository. `scripts/download_weights.py` fetches them
from their original publishers.

## C-RADIOv4-SO400M

- Publisher: NVIDIA Corporation
- Source: https://huggingface.co/nvidia/C-RADIOv4-SO400M
- License: [NVIDIA Open Model License](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf)
- Use: frozen visual feature extractor, downloaded to `vfms/cradio/`

Licensed by NVIDIA Corporation under the NVIDIA Open Model License.

## MoGe-2 ViT-B

- Publisher: Microsoft Corporation
- Source: https://github.com/microsoft/MoGe, weights at https://huggingface.co/Ruicheng/moge-2-vitb-normal
- License: MIT (code and weights)
- Use: frozen geometry feature extractor. The model code is vendored in
  `third_party/MoGe/` with its license at `third_party/MoGe/LICENSE`; weights
  are downloaded to `vfms/moge/`.

The vendored MoGe code includes DINOv2 (Meta Platforms, Inc.), licensed under
the Apache License 2.0, also reproduced in `third_party/MoGe/LICENSE`.

## RVM (Recurrent Video MAE), small

- Publisher: Google DeepMind
- Source: https://github.com/google-deepmind/representations4d
- License: Apache License 2.0 (code), Creative Commons Attribution 4.0 (weights)
- Use: frozen recurrent video feature extractor. `corridorkey/rvm.py` is a
  PyTorch port of the reference architecture; weights are downloaded to
  `vfms/rvm/`.

## Hiera (the GreenFormer encoder)

- Publisher: Meta Platforms, Inc.
- Source: https://github.com/facebookresearch/hiera; the PyTorch implementation used here is timm's
  `hiera_base_plus_224.mae_in1k_ft_in1k` (https://github.com/huggingface/pytorch-image-models)
- License: Apache License 2.0 (Hiera code and timm); Creative Commons Attribution-NonCommercial 4.0 International
  (Hiera's model weights, https://github.com/facebookresearch/hiera/blob/main/LICENSE.models)
- Use: the image encoder of the GreenFormer models (`--arch gf`), the network of the original CorridorKey. The fork
  builds the encoder with timm without downloading any weights; its GreenFormer weight files are fine-tuned
  from the original CorridorKey v1.0 weights, whose encoder was initialised from the Hiera weights above.
