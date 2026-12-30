# Third-party code

## contrastive-unpaired-translation (CUT)

- Source: https://github.com/taesungp/contrastive-unpaired-translation
- Authors: Taesung Park, Jun-Yan Zhu
- License: BSD. The full original license file is kept in `model_pkg/third_party/cut/LICENSE`.
  It also holds the notices of the projects CUT is built on: CycleGAN (BSD), pix2pix (BSD),
  DCGAN (BSD), stylegan2-pytorch (MIT) and StyleGAN2 (Nvidia Source Code License-NC).
- Version: the commit number was not recorded.

| File here | Original file |
|---|---|
| `model_pkg/third_party/cut/cut_model.py` | `models/cut_model.py`, parts of `models/base_model.py` |
| `model_pkg/third_party/cut/networks.py` | `models/networks.py` |
| `model_pkg/third_party/cut/patchnce.py` | `models/patchnce.py` |

Changes: comments removed; networks, losses and options that this configuration does not use
removed; device selection by CUDA index replaced by an explicit device. The StyleGAN2 networks
are not included. Three tensors are made contiguous in memory (the cropped output of `Upsample`,
the sampled patches in `PatchSampleF`, the transposed features in `PatchNCELoss`), because a
convolution on Apple MPS returned wrong values for a non-contiguous input; the values themselves do
not change. Losses, layers, initialization, optimizers and the update order are unchanged.

## Python packages

Installed from `requirements.lock`, not included here. Each package keeps its own license.

## Paper

Park, T., Efros, A. A., Zhang, R., Zhu, J.-Y.: Contrastive Learning for Unpaired
Image-to-Image Translation. ECCV 2020.
