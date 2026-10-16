"""Evaluate a saved checkpoint or regenerate graphs from an existing predictions CSV."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import webbrowser

import numpy as np
from reporting import save_training_history, write_evaluation

BASE_DIR=Path(__file__).resolve().parent


def load_classes(path):
    mapping=json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(mapping,dict) or sorted(mapping.values())!=list(range(len(mapping))):
        raise ValueError("The class mapping must contain consecutive indices starting at zero.")
    return sorted(mapping,key=mapping.get)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=BASE_DIR/"corn_model_mobilenetv2_random.h5")
    parser.add_argument("--classes",type=Path,default=BASE_DIR/"classes.json")
    parser.add_argument("--data",type=Path,default=BASE_DIR/"dataset"/"Test")
    parser.add_argument("--predictions",type=Path,help="Regenerate reports without TensorFlow inference.")
    parser.add_argument("--history",type=Path,help="Actual training_history.json from the SAME run as the checkpoint.")
    parser.add_argument("--output",type=Path,help="New report directory. Defaults to a timestamp under reports/evaluation.")
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--show",action="store_true",help="Open the completed HTML report in the browser.")
    args=parser.parse_args()
    if args.batch_size<1:parser.error("--batch-size must be positive")
    output=args.output or BASE_DIR/"reports"/"evaluation"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory to keep reports from different runs separate.")
    classes=load_classes(args.classes)
    metadata={"evaluated_at_utc":datetime.now(timezone.utc).isoformat(),
              "preprocessing":{"size":[224,224],"color":"RGB","interpolation":"nearest","scaling":"1/255","augmentation":False},
              "caveat":"The current training script monitors dataset/Test as validation data. Results on that folder are preliminary and do not establish independent generalization."}
    if args.predictions:
        with args.predictions.open(newline="",encoding="utf-8") as f:
            reader=csv.DictReader(f)
            if not set(["image","actual"]+classes).issubset(reader.fieldnames or []):
                raise ValueError("Predictions CSV must include image, actual, and one probability column per class.")
            rows=list(reader)
        filenames=[r["image"] for r in rows]
        actual=np.asarray([classes.index(r["actual"]) for r in rows],dtype=int)
        probabilities=np.asarray([[float(r[c]) for c in classes] for r in rows])
        metadata["predictions_source"]=str(args.predictions.resolve())
    else:
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        if not args.model.is_file():raise FileNotFoundError(args.model)
        if not args.data.is_dir():raise FileNotFoundError(args.data)
        folders={p.name for p in args.data.iterdir() if p.is_dir()}
        if folders!=set(classes):raise ValueError(f"Evaluation class folders must match {classes}; found {sorted(folders)}")
        generator=ImageDataGenerator(rescale=1.0/255.0).flow_from_directory(
            str(args.data),target_size=(224,224),color_mode="rgb",batch_size=args.batch_size,
            class_mode="categorical",classes=classes,shuffle=False,interpolation="nearest")
        if not generator.samples:raise ValueError("No evaluation images found.")
        model=load_model(args.model,compile=False)
        probabilities=model.predict(generator,verbose=1)
        actual=generator.classes
        filenames=generator.filenames
        metadata.update(model=str(args.model.resolve()),model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),data=str(args.data.resolve()))
    if args.history:
        history=json.loads(args.history.read_text(encoding="utf-8"))
        save_training_history(history,output)
        metadata["history_source"]=str(args.history.resolve())
    report=write_evaluation(actual,probabilities,classes,filenames,output,metadata)
    print(f'Accuracy: {100*report["accuracy"]:.2f}% ({report["correct"]}/{report["total"]})')
    print("Report:",output.resolve()/"report.html")
    if args.show:webbrowser.open((output.resolve()/"report.html").as_uri())


if __name__=="__main__":main()
