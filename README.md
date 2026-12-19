# Corn Seed Analysis

Corn seed image classification into **Broken**, **Discolored**, and **Healthy**
using a frozen MobileNetV2 backbone and a trained classification head.

## Measured results — 16 October 2026

| Checkpoint | Accuracy | Correct views | Training curves |
| --- | --- | --- | --- |
| Existing saved checkpoint | 96.75% | 1,935 / 2,000 | Historical epoch values unavailable |
| New five-epoch run | 96.90% | 1,938 / 2,000 | Recorded during this run |

The current training pipeline monitors `dataset/Test` as validation data.
These results describe development validation performance, not independent
external testing. Counts refer to image views, not independent kernels.
The new run's curves must not be attributed to the original checkpoint.

![Measured training curves for the new run](docs/results/new-five-epoch-run/training_curves.png)

![Confusion matrix for the new run](docs/results/new-five-epoch-run/confusion_matrix.png)

See [all saved results](docs/results/README.md) for accuracy, precision,
recall, F1-score, confusion matrices, and the underlying metrics.

## Other Particles test

The saved MobileNetV2 model rejected **599 of 600 image views (99.83%)**
when only Healthy predictions were accepted. One image passed as Healthy.

| Predicted class | Image views | Share |
| --- | ---: | ---: |
| Broken | 347 | 57.83% |
| Discolored | 252 | 42.00% |
| Healthy | 1 | 0.17% |

The model has no Other Particles label, so exact classification accuracy
on these images was **0% (0/600)**. The rejection rate counts Broken and
Discolored predictions together. Mean confidence in the predicted class
was 84.94%.

From the repository root, use a Python environment with the dependencies
in `requirements.txt` installed and run:

```powershell
py evaluate_other_particles.py
```

The [script](evaluate_other_particles.py) reads `dataset/Test/Other Particals`
(spelled as stored), prints the summary, and saves per-image predictions to
`reports/other_particles_predictions.csv`.

## Run in the VS Code terminal

Install Python dependencies into your project's virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The repository includes all 2,600 test images. For training, supply
`dataset/Train` with the three classes in `classes.json`.
Before running either three-class command below, temporarily move
`dataset/Test/Other Particals` outside `dataset/Test` so only Broken,
Discolored, and Healthy remain. Restore it before running the Other Particles test.

Evaluate the existing checkpoint and open its graph report:

```powershell
.\.venv\Scripts\python.exe evaluate.py --show
```

Train a separate model and record real training/validation curves:

```powershell
.\.venv\Scripts\python.exe train.py --epochs 5
```

New runs save their models, histories, and reports to timestamped folders under
`reports/`. These runtime outputs are ignored by Git; selected measured results
are published under `docs/results/`. The new trained model weights remain local.

[Detailed evaluation and reporting instructions](RESULTS.md).

## Verify the metrics exporter

```powershell
.\.venv\Scripts\python.exe -m unittest test_reporting -v
```
