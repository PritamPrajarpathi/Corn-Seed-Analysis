# Seminar 3 measured results

Evaluation snapshots generated from the VS Code terminal on 16 October 2026.
Both checkpoints were evaluated on the same 2,000 image views with RGB resizing
to 224 × 224, nearest-neighbor interpolation, scaling by 1/255, no augmentation,
and no shuffling. Class order: Broken, Discolored, Healthy.

| Checkpoint | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | --- | --- | --- | --- |
| Existing checkpoint | 96.75% | 97.28% | 96.67% | 96.90% |
| New five-epoch checkpoint | 96.90% | 97.41% | 96.67% | 96.98% |

## Existing checkpoint

[Combined HTML report](existing-checkpoint/report.html) ·
[Raw metrics](existing-checkpoint/metrics.json) ·
[Class metrics CSV](existing-checkpoint/class_metrics.csv)

![Existing checkpoint class metrics](existing-checkpoint/class_metrics.png)

## New five-epoch checkpoint

[Combined HTML report](new-five-epoch-run/report.html) ·
[Raw metrics](new-five-epoch-run/metrics.json) ·
[Class metrics CSV](new-five-epoch-run/class_metrics.csv) ·
[Measured epoch history](new-five-epoch-run/training_history.csv)

![New checkpoint class metrics](new-five-epoch-run/class_metrics.png)

![Measured training and validation curves](new-five-epoch-run/training_curves.png)

Download a folder to view its HTML report locally with its accompanying images.
PNG and SVG figures, confusion counts, and prediction CSVs are included.
Checkpoint SHA-256 values are recorded in each metrics JSON. Model weights and
dataset images are not part of these snapshots. The original checkpoint has no
available historical training curves; all displayed curves belong to the new run.

The training pipeline monitors `dataset/Test` as validation data, so these are
development measurements rather than an independent test of generalization.
