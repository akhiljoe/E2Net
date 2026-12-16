# Third-party notices

| Part of this repository | Derived from | Licence |
|---|---|---|
| `src/e2net/models/e2net.py`, `ASPPBranch` and `SeparableConv2d` in `layers.py`, parts of `data.py`, `engine.py` | [LiteSeg](https://github.com/tahaemara/LiteSeg), Taha Emara | CC BY-NC 4.0, personal and research use |
| `EfficientNet`, `MBConv` in `src/e2net/models/efficientnet.py` | [EfficientNet-PyTorch](https://github.com/lukemelas/EfficientNet-PyTorch), Luke Melas-Kyriazi | [Apache 2.0](licenses/Apache-2.0.txt) |
| `EfficientNetLite`, `LiteMBConv` in `src/e2net/models/efficientnet.py` | [EfficientNet-Lite](https://github.com/RangiLyu/EfficientNet-Lite), RangiLyu, copyright 2020-2021 | [Apache 2.0](licenses/Apache-2.0.txt) |
| `src/e2net/models/mobilenetv3.py` | [mobilenetv3.pytorch](https://github.com/d-li14/mobilenetv3.pytorch), Duo Li, copyright 2019 | [MIT](licenses/mobilenetv3.pytorch-MIT.txt) |

All of these files were modified: restructured, typed and merged.

The [Cityscapes](https://www.cityscapes-dataset.com/license/) dataset is not included. Its terms do not
allow redistribution and limit the data, and anything derived from it, to non-commercial use.

The code in `original/` is the 2021 research code. It contains modified copies of the projects above and of:

| File | Source | Licence |
|---|---|---|
| `original/MobileNetV2.py` | [MobileNet-V2-Pytorch](https://github.com/ericsun99/MobileNet-V2-Pytorch), ericsun99 | [BSD 2-Clause](licenses/MobileNet-V2-Pytorch-BSD-2-Clause.txt) |
| `original/flops_counter.py` | [flops-counter.pytorch](https://github.com/sovrasov/flops-counter.pytorch), Vladislav Sovrasov | [MIT](licenses/flops-counter.pytorch-MIT.txt) |

The thesis in `thesis/` is by Akhil Joe. Figures in it that are credited to other authors, including Cityscapes
images, remain under the terms of their owners.
