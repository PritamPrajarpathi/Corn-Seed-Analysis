# Corn seed classification results

Run these commands in the project's VS Code terminal with its `.venv` selected.

## Graphs for the existing saved checkpoint

```powershell
.\.venv\Scripts\python.exe evaluate.py --show
```

The default checkpoint is `corn_model_mobilenetv2_random.h5`. The command reads
`classes.json`, processes `dataset/Test` without shuffling or augmentation, and
creates a new timestamped report under `reports/evaluation/`.

The report includes overall accuracy, precision, recall, F1-score, confusion
counts, and a confusion matrix normalized by actual class. Each graph has a
high-resolution PNG and editable SVG. Metrics and predictions also have JSON/CSV
exports. Open `report.html` for the combined view.

## Real training and validation curves

```powershell
.\.venv\Scripts\python.exe train.py --epochs 5
```

Training saves a separate model and class mapping under `reports/training/`,
together with measured epoch history, training/validation accuracy and loss
curves, and evaluation graphs. Each run has a separate timestamped folder.
It preserves the existing saved checkpoint and top-level class mapping.
The CSV logger writes measured epochs during training.

The existing checkpoint does not contain its historical epoch-by-epoch values.
Its training curves cannot be recovered or reconstructed honestly. Curves from
a new run describe the new checkpoint, even when both use the same architecture.

## Regenerate graphs from saved predictions

```powershell
.\.venv\Scripts\python.exe evaluate.py --predictions 'reports\evaluation\RUN\predictions.csv' --show
```

To include an existing measured history explicitly, add
`--history 'reports\training\RUN\training_history.json'`. Use history from the
same model run as the supplied checkpoint or predictions.

## Interpretation for Seminar 3

The current training script passes `dataset/Test` as validation data during
training. Results on this folder are development measurements rather than an
independent test of generalization. Both accuracy and class metrics refer to
individual image views, not independent kernels.

The existing-checkpoint evaluation on 16 October 2026 reproduced 96.75% accuracy
(1,935/2,000). It labeled 46 Discolored and 13 Broken views as Healthy. Discuss
these missed defects alongside overall accuracy. Do not claim that the visual
Healthy class establishes seed viability or chemical safety.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest test_reporting.py
```
