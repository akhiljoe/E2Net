# E2Net

E2Net is a small encoder-decoder network for real-time semantic segmentation of street scenes. It was developed
for the master's thesis *E2Net: Efficient Encoder Network for Real Time Semantic Image Segmentation in Autonomous
Driving* (Akhil Joe, 2021). Read the [full thesis (PDF)](thesis/E2Net_Thesis_Akhil_Joe_2021.pdf).

The research was done in 2021. The code in `src/` was rebuilt in 2026 from the original code, which is kept in
[`original/`](original). The rebuilt model loads the 2021 weights and matches the original outputs to within 2e-5.

![Predicted segmentation of three Cityscapes validation scenes](results/figures/predictions.png)

*Predictions on three Cityscapes validation scenes.*

## Results

Cityscapes, 19 classes, 500 validation images. The thesis scores are the mean of the last five validation
measurements of each run, on a 512×1024 centre crop. The re-evaluated scores come from one saved checkpoint per
model, computed with this code.

| Backbone | Parameters | Thesis mIoU | Re-evaluated, centre crop | Re-evaluated, full image |
|---|---|---|---|---|
| EfficientNet-b0 | 6.17 M | 67.5 | 67.0 | 68.2 |
| EfficientNet-b1 | 8.68 M | 67.8 | 67.6 | 68.8 |
| EfficientNet-Lite0 | 4.28 M | 61.0 | 60.6 | 62.1 |
| EfficientNet-Lite1 | 5.04 M | 57.6 | 57.1 | 58.6 |
| MobileNetV3-Small | 2.71 M | 50.6 | 49.2 | 49.2 |

### Experiments

Thesis mIoU (%) for the five stages. Each stage has one config per backbone in `configs/`.

| Backbone | 1. Baseline | 2. ELU, no batch norm | 3. Initial block | 4. Coarse pre-training | 5. Tuned |
|---|---|---|---|---|---|
| EfficientNet-b0 | 53.8 | 48.8 | 64.3 | 65.7 | **67.5** |
| EfficientNet-b1 | 55.8 | 51.1 | 66.0 | 66.6 | **67.8** |
| EfficientNet-Lite0 | 35.8 | 32.3 | 49.3 | 55.2 | **61.0** |
| EfficientNet-Lite1 | 33.0 | 30.7 | 47.9 | 47.8 | **57.6** |
| MobileNetV3-Small | 33.0 | 32.6 | 46.8 | 48.1 | **50.6** |

![Validation mIoU per epoch for each stage](results/figures/validation_miou.png)

### Category IoU

Validation IoU (%) of the stage 5 checkpoints on the centre crop, averaged over the classes in each category.

| Backbone | Flat | Nature | Object | Sky | Construction | Human | Vehicle |
|---|---|---|---|---|---|---|---|
| EfficientNet-b0 | 87.4 | 71.6 | 51.5 | 85.9 | 57.0 | 64.0 | 69.8 |
| EfficientNet-b1 | 87.1 | 70.7 | 52.9 | 85.5 | 56.6 | 64.8 | 71.7 |
| EfficientNet-Lite0 | 86.3 | 69.0 | 45.0 | 83.0 | 51.4 | 58.3 | 58.1 |
| EfficientNet-Lite1 | 84.3 | 67.6 | 37.2 | 82.4 | 47.7 | 54.1 | 55.3 |
| MobileNetV3-Small | 82.2 | 64.7 | 31.6 | 75.9 | 41.5 | 45.5 | 40.7 |

The category table from the thesis uses a different measurement. It is in [`results/`](results), with the
per-class scores, the training curves and the thesis graphs.

### Speed

| Backbone | Thesis FPS | Measured FPS |
|---|---|---|
| EfficientNet-b0 | 62.9 | 38–47 |
| EfficientNet-b1 | 40.1 | 25–28 |
| EfficientNet-Lite0 | 44.0 | 40–54 |
| EfficientNet-Lite1 | 55.1 | 33–41 |
| MobileNetV3-Small | 19.0 | 48–58 |

Measured with `scripts/benchmark.py` on an RTX 2060: batch size 1, 512×1024, 32-bit precision, range of three
runs. The thesis speeds were not reproduced, and their hardware is not recorded.

## Architecture

![E2Net architecture](results/figures/architecture_overview.png)

*Diagram from the thesis, with the two example pictures replaced by drawings. The initial optimizer is called the
initial block in the code. In the code, the backbone reads the input image directly, and the pyramid also has a
global average pooling branch.*

### Layer by layer

![Detailed E2Net architecture with the output size of every step](results/figures/architecture.png)

Sizes are for EfficientNet-b0 and a 512×1024 image.

- **Initial block:** a convolution and a max pooling run in parallel, as in ENet. It keeps fine detail at 1/4 of the
  image size for the decoder.
- **Backbone:** extracts features at 1/32 of the image size. EfficientNet-b1 has the same layout with more blocks.
  MobileNetV3-Small outputs 96 channels instead of 1280.
- **ASPP:** looks at the features with four dilation rates and a global average, then reduces everything to
  96 channels.
- **Decoder:** upsamples the result, joins it with the initial block and predicts 19 class scores for each pixel.

Stages 1 and 2 use two strided convolutions instead of the initial block. Stage 2 also replaces batch norm and ReLU
in the decoder and the global pooling branch with ELU.

## Installation

Python 3.10 or later. For a GPU, first install the [PyTorch build](https://pytorch.org/get-started/locally/) that
matches your CUDA version.

```bash
pip install -e ".[dev]"
```

## Data

Download `leftImg8bit_trainvaltest`, `gtFine_trainvaltest` and, for stage 4, `gtCoarse` from the
[Cityscapes website](https://www.cityscapes-dataset.com/) and arrange them like this:

```text
cityscapes/
├── leftImg8bit/{train,val}/<city>/*_leftImg8bit.png
├── gtFine/{train,val}/<city>/*_gtFine_labelIds.png
└── gtCoarse/{train,val}/<city>/*_gtCoarse_labelIds.png
```

## Trained weights

The weights from 2021 are in the [v1.0.0 release](https://github.com/akhiljoe/E2Net/releases/tag/v1.0.0). Put them in
`checkpoints/`. They are the stage 5 models in the results table.

| File | Config | Epoch |
|---|---|---|
| `e2net_b0.pth` | `configs/stage5_tuned/b0.yaml` | 191 |
| `e2net_b1.pth` | `configs/stage5_tuned/b1.yaml` | 135 |
| `e2net_lite0.pth` | `configs/stage5_tuned/lite0.yaml` | 249 |
| `e2net_lite1.pth` | `configs/stage5_tuned/lite1.yaml` | 119 |
| `e2net_mobilenetv3.pth` | `configs/stage5_tuned/mobilenetv3.yaml` | 131 |

They were trained on Cityscapes and are for non-commercial use only.

## Usage

```bash
# Train, and continue an interrupted run
python scripts/train.py --config configs/stage5_tuned/b0.yaml --data cityscapes --output runs/b0
python scripts/train.py --config configs/stage5_tuned/b0.yaml --data cityscapes --output runs/b0 --resume runs/b0/last.pth

# Evaluate on the thesis centre crop, or on the full image
python scripts/evaluate.py --config configs/stage5_tuned/b0.yaml --weights checkpoints/e2net_b0.pth --data cityscapes
python scripts/evaluate.py --config configs/stage5_tuned/b0.yaml --weights checkpoints/e2net_b0.pth --data cityscapes --view full

# Segment your own images
python scripts/predict.py street.png --config configs/stage5_tuned/b0.yaml --weights checkpoints/e2net_b0.pth --output predictions

# Measure speed, redraw the figures, run the tests
python scripts/benchmark.py
python scripts/plot_results.py
python scripts/plot_architecture.py
pytest
```

## Limitations

- No model was retrained from scratch with the rebuilt code. The saved weights were re-evaluated.
- Scores are for the validation set, which was also used to choose settings. There is no test-set score.
- EfficientNet-b0 and b1 start from ImageNet weights in every stage. The Lite and MobileNetV3 backbones start from
  random weights, so the backbones are not compared on equal terms.
- The stage 5 runs have different lengths: 250 epochs for b0 and Lite0, about 140 for the others.
- The stage 3 learning rate is inferred, and the thesis and the experiment sheet disagree on the rate for stages
  1 and 2 (1e-7 and 1e-8). The configs use 1e-7.
- The original training validated on randomly flipped images and added the last training batch to the score. The
  rebuilt code does neither. The effect on the scores above is at most 1.4 points, including checkpoint choice.

## Licence

[CC BY-NC 4.0](LICENSE), because the model is derived from LiteSeg. Some files come from projects with other
licences; see [NOTICE.md](NOTICE.md).

## Citation

```bibtex
@mastersthesis{joe2021e2net,
  author = {Akhil Joe},
  title  = {E2Net: Efficient Encoder Network for Real Time Semantic Image Segmentation in Autonomous Driving},
  year   = {2021}
}
```
