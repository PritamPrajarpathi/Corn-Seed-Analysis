"""Reproducible classification metrics and seminar figures (no TensorFlow import)."""
import csv
import html
import json
from pathlib import Path

import numpy as np


def classification_metrics(actual, predicted, class_names):
    names = list(class_names)
    y = np.asarray(actual)
    p = np.asarray(predicted)
    if not names or len(set(names)) != len(names):
        raise ValueError("Class names must be nonempty and unique.")
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Actual and predicted labels must be equal-length, nonempty vectors.")
    for values in (y, p):
        if not np.issubdtype(values.dtype, np.integer) or np.any(values < 0) or np.any(values >= len(names)):
            raise ValueError("Labels must be integer indices in the class mapping.")
    matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    np.add.at(matrix, (y, p), 1)
    rows = []
    for i, name in enumerate(names):
        tp = int(matrix[i, i])
        support = int(matrix[i].sum())
        predicted_count = int(matrix[:, i].sum())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(dict(class_name=name, precision=precision, recall=recall, f1=f1, support=support))
    correct = int(np.trace(matrix))
    total = len(y)
    return dict(classes=names, total=total, correct=correct, incorrect=total-correct,
                accuracy=correct/total, confusion_matrix=matrix.tolist(), per_class=rows,
                macro_average={m: float(np.mean([r[m] for r in rows])) for m in ("precision", "recall", "f1")},
                weighted_average={m: sum(r[m]*r["support"] for r in rows)/total for m in ("precision", "recall", "f1")},
                zero_division=0)


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.titleweight": "bold"})
    return plt


def _save(plt, fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=220, bbox_inches="tight")
    fig.savefig(folder / (name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_evaluation(report, output_dir):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    values = [100*report["accuracy"], 100*(1-report["accuracy"])]
    bars = ax.bar(["Correct", "Incorrect"], values, color=["#237b4b", "#c95c39"], width=.55)
    ax.bar_label(bars, labels=[f"{v:.2f}%\n({n:,} views)" for v,n in zip(values, [report["correct"], report["incorrect"]])], padding=8)
    ax.set(ylim=(0, 112), ylabel="Evaluated views (%)", title=f'Overall accuracy: {100*report["accuracy"]:.2f}%')
    ax.set_yticks(range(0,101,20))
    ax.text(.5, -.16, f'{report["total"]:,} image views. Designated evaluation folder.', transform=ax.transAxes, ha="center", fontsize=10)
    _save(plt, fig, folder, "accuracy")

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    x = np.arange(len(report["classes"]))
    for i, (metric, color) in enumerate(zip(("precision", "recall", "f1"), ("#237b4b", "#d99a23", "#397ba0"))):
        values = [100*r[metric] for r in report["per_class"]]
        bars = ax.bar(x+(i-1)*.25, values, width=.25, label={"f1":"F1-score"}.get(metric,metric.title()), color=color)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=10)
    ax.set(xticks=x, xticklabels=report["classes"], ylim=(0,116), ylabel="Score (%)", title="Precision, recall, and F1-score by class")
    ax.set_yticks(range(0,101,20))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.10), ncol=3, frameon=False)
    _save(plt, fig, folder, "class_metrics")

    matrix = np.asarray(report["confusion_matrix"])
    supports = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, supports, out=np.zeros_like(matrix,dtype=float), where=supports!=0)*100
    for name, values, is_percent in (("confusion_matrix",matrix,False), ("confusion_matrix_normalized",normalized,True)):
        fig, ax = plt.subplots(figsize=(8, 6.3), layout="constrained")
        im = ax.imshow(values, cmap="Greens", vmin=0, vmax=100 if is_percent else max(int(matrix.max()),1))
        fig.colorbar(im, ax=ax, label="Actual-class views (%)" if is_percent else "Image views")
        ax.set(xticks=np.arange(len(matrix)), yticks=np.arange(len(matrix)), xticklabels=report["classes"], yticklabels=report["classes"],
               xlabel="Predicted class", ylabel="Actual class", title="Confusion matrix" + (" (row percentages)" if is_percent else " (counts)"))
        cutoff = (100 if is_percent else max(int(matrix.max()),1))*.5
        for row in range(len(matrix)):
            for col in range(len(matrix)):
                label = f"{values[row,col]:.2f}%" if is_percent else str(matrix[row,col])
                ax.text(col,row,label,ha="center",va="center",fontsize=16,color="white" if values[row,col]>cutoff else "#163825")
        _save(plt, fig, folder, name)


def save_training_history(history, output_dir):
    """Write only measured epochs. Never interpolate or fabricate missing history."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    clean = {str(k): [float(v) for v in values] for k,values in history.items()}
    if not clean or not clean.get("loss") or not clean.get("accuracy"):
        raise ValueError("Training history must contain measured loss and accuracy.")
    n = len(clean["loss"])
    if any(len(values)!=n or not np.isfinite(values).all() for values in clean.values()):
        raise ValueError("History series must be finite and have the same epoch count.")
    (folder/"training_history.json").write_text(json.dumps(clean,indent=2),encoding="utf-8")
    with (folder/"training_history.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(["epoch"]+list(clean))
        for i in range(n): writer.writerow([i+1]+[values[i] for values in clean.values()])
    plt = _pyplot()
    epochs = np.arange(1,n+1)
    fig, axes = plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for ax, metric, label in zip(axes,("accuracy","loss"),("Accuracy","Cross-entropy loss")):
        ax.plot(epochs,clean[metric],"o-",color="#237b4b",label="Training")
        if "val_"+metric in clean:
            ax.plot(epochs,clean["val_"+metric],"s-",color="#d99a23",label="Validation")
        ax.set(title=label,xlabel="Epoch",ylabel=label,xticks=epochs)
        if metric=="accuracy": ax.set_ylim(0,1.05)
        ax.legend(frameon=False)
    _save(plt,fig,folder,"training_curves")
    return clean


def write_evaluation(actual, probabilities, class_names, filenames, output_dir, metadata=None):
    folder=Path(output_dir)
    folder.mkdir(parents=True,exist_ok=True)
    probabilities=np.asarray(probabilities)
    if probabilities.shape!=(len(actual),len(class_names)) or not np.isfinite(probabilities).all():
        raise ValueError("Probabilities must be a finite sample-by-class matrix.")
    if np.any(probabilities<0) or not np.allclose(probabilities.sum(axis=1),1,atol=1e-4):
        raise ValueError("Each Softmax row must contain nonnegative probabilities that sum to one.")
    if len(filenames)!=len(actual): raise ValueError("Filenames and predictions must align.")
    predicted=probabilities.argmax(axis=1)
    report=classification_metrics(actual,predicted,class_names)
    report["metadata"]=dict(metadata or {})
    (folder/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    with (folder/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["image","actual","predicted"]+list(class_names))
        for filename,a,p,probs in zip(filenames,actual,predicted,probabilities):
            writer.writerow([filename,class_names[int(a)],class_names[int(p)]]+[float(v) for v in probs])
    with (folder/"class_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["class","precision","recall","f1_score","support"])
        for r in report["per_class"]:writer.writerow([r["class_name"],r["precision"],r["recall"],r["f1"],r["support"]])
        for key in ("macro_average","weighted_average"):
            r=report[key];writer.writerow([key,r["precision"],r["recall"],r["f1"],report["total"]])
    with (folder/"confusion_matrix.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["actual / predicted"]+list(class_names))
        writer.writerows([name]+row for name,row in zip(class_names,report["confusion_matrix"]))
    plot_evaluation(report,folder)
    _write_html(report,folder)
    return report


def _write_html(report, folder):
    escape=html.escape
    caveat=report["metadata"].get("caveat", "Results characterize the supplied evaluation images.")
    rows="".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in
        [r["class_name"],f'{100*r["precision"]:.2f}%',f'{100*r["recall"]:.2f}%',f'{100*r["f1"]:.2f}%',r["support"]])+"</tr>" for r in report["per_class"])
    figures="".join(f'<figure><img src="{name}.png" alt="{title}"><figcaption>{title}</figcaption></figure>' for name,title in
        [("accuracy","Overall accuracy"),("class_metrics","Class metrics"),("confusion_matrix","Confusion matrix counts"),("confusion_matrix_normalized","Confusion matrix row percentages")])
    training='<figure><img src="training_curves.png" alt="Measured training and validation history"><figcaption>Measured training history</figcaption></figure>' if (folder/"training_history.json").exists() else '<p>No training history was supplied for this report. Run training to record measured epoch curves.</p>'
    document=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Corn seed classification results</title>
<style>body{{font:17px/1.55 Arial,sans-serif;color:#173825;max-width:1050px;margin:40px auto;padding:0 24px}}h1{{font-size:32px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #cddbcf}}figure{{margin:36px 0}}img{{max-width:100%;height:auto}}figcaption{{color:#526659}}.note{{background:#fff6dc;padding:18px}}</style>
<h1>Corn seed classification results</h1><p><strong>Accuracy: {100*report["accuracy"]:.2f}%</strong> ({report["correct"]:,} / {report["total"]:,} image views)</p><p class="note">{escape(caveat)}</p>
<table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Views</th></tr></thead><tbody>{rows}</tbody></table>{figures}<h2>Training curves</h2>{training}
<p>Machine-readable metrics, predictions, and confusion counts accompany this report.</p></html>'''
    (folder/"report.html").write_text(document,encoding="utf-8")
