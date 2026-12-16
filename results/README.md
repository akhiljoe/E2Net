# Results data

| File | Contents |
|---|---|
| `validation_miou.csv` | Validation mIoU per epoch from the 2021 training logs, for all 25 experiments |
| `evaluation.csv` | Scores of the five saved checkpoints, computed with this repository |
| `thesis_category_iou.csv` | Category IoU table as printed in the thesis |
| `figures/` | Figures generated with this repository |
| `thesis_figures/` | Training graphs from the thesis |

`original_run` in `validation_miou.csv` is the run number used during the research. Scores measured on coarse
labels are left out of stage 4.

## Category scores

A category score is the mean IoU of its classes. The vehicle category covers car, truck, bus, train and
motorcycle, without bicycle.

In `thesis_category_iou.csv`, the stage 1 categories are scores on the validation set at the last epoch. The
categories for stages 2 to 5 are scores on the last **training** batch, so they are not comparable with stage 1
or with validation results. The `miou` column is validation mIoU for every row. Use `evaluation.csv` for
validation category scores of the final models.

## Thesis figures

Eight graphs from the thesis are not included here because they do not show the logged data of the reported run: the mIoU graphs for
EfficientNet-b0, EfficientNet-b1 and MobileNetV3 in stage 1, both MobileNetV3 graphs in stage 4, both
comparison graphs in stage 4 and the mIoU comparison in stage 5. `figures/validation_miou.png` shows the
logged validation mIoU for all of them.

`thesis_figures/inference_speed.png` shows the speeds reported in the thesis. They were not reproduced; see
the main README.
