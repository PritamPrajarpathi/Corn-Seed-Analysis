from pathlib import Path
import csv,json,numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
d=json.loads(Path("classes.json").read_text())
labels=sorted(d,key=d.get)
g=ImageDataGenerator(rescale=1/255).flow_from_directory("dataset/Test",classes=["Other Particals"],target_size=(224,224),class_mode=None,shuffle=False,interpolation="nearest")
m=load_model("corn_model_mobilenetv2_random.h5",compile=False)
p=m.predict(g,verbose=0)
assert p.shape==(g.samples,len(labels)) and np.allclose(p.sum(1),1,atol=.0001)
a=p.argmax(1)
Path("reports").mkdir(exist_ok=True)
with open("reports/other_particles_predictions.csv","w",newline="") as f:
 w=csv.writer(f)
 w.writerow(["image","prediction","confidence",*labels])
 for name,i,row in zip(g.filenames,a,p):w.writerow([name,labels[i],row[i],*row])
total = len(a)
counts = dict(zip(labels, np.bincount(a, minlength=len(labels))))
correct = sum(counts.get(name, 0) for name in ("Other Particals", "Other Particles"))
rejected = total - counts["Healthy"]

print(f"\nOther Particles test ({total} images)")
print(f"{'Prediction':<20}{'Count':>8}{'Share':>10}{'Score >= 95%':>16}")
for i, label in enumerate(labels):
    count = counts[label]
    high = np.count_nonzero((a == i) & (p[:, i] >= 0.95))
    print(f"{label:<20}{count:>8}{count / total:>10.2%}{high:>16}")

print(f"\nOther Particles accuracy: {correct / total:.2%} ({correct}/{total})")
if not {"Other Particals", "Other Particles"}.intersection(labels):
    print("The model has no Other Particles class, so it cannot predict this label.")
print(f"Rejection rate (all non-Healthy predictions): {rejected / total:.2%} ({rejected}/{total})")
print(f"Mean prediction confidence: {p.max(axis=1).mean():.2%}")
print("Predictions saved to reports/other_particles_predictions.csv")
