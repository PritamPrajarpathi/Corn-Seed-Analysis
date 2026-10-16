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

## Run in the VS Code terminal

Install Python dependencies into your project's virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Provide class folders under `dataset/Train` and `dataset/Test`. The class
mapping is in `classes.json`. Dataset images are not included in this repository.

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
