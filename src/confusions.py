"""Which classes does the best single model (MaxViT-T) mix up on the test set? No GPU needed."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUNS = [f"maxvit_t_s{s}_lr3e-04" for s in (0, 1, 2)]

with open(ROOT / "splits/test.csv", newline="") as fh:
    rows = list(csv.DictReader(fh))
names = {int(r["label"]): r["class"] for r in rows}
y = np.array([int(r["label"]) for r in rows])

pairs, probs = Counter(), 0
for run in RUNS:
    data = np.load(ROOT / "results" / run / "logits.npz")
    assert (data["test_labels"] == y).all(), "Label order differs from splits/test.csv"
    z = data["test_logits"].astype(np.float64)
    z = np.exp(z - z.max(axis=1, keepdims=True))
    probs = probs + z / z.sum(axis=1, keepdims=True) / len(RUNS)
    guess = data["test_logits"].argmax(1)
    for true, pred in zip(y, guess):
        if true != pred:  # count both directions together
            pairs[tuple(sorted((int(true), int(pred))))] += 1

# Table: mistakes per run between two classes (each class has 16 test images)
table = [{"class_1": names[a], "class_2": names[b], "mistakes_of_32": f"{n / len(RUNS):.1f}"}
         for (a, b), n in pairs.most_common(12)]
(ROOT / "results/tables").mkdir(exist_ok=True)
with open(ROOT / "results/tables/test_confusions.csv", "w", newline="") as fh:
    writer = csv.DictWriter(fh, table[0].keys())
    writer.writeheader()
    writer.writerows(table)
total = sum(pairs.values())
print(f"Mistakes per run: {total / len(RUNS):.0f} of {len(y)}")
print(f"The 12 most confused pairs cause {100 * sum(n for _, n in pairs.most_common(12)) / total:.0f}% of them")
for r in table:
    print(f"{r['mistakes_of_32']:>5} of 32  {r['class_1']} / {r['class_2']}")

# Figure: for the 8 most confused pairs, the mistake with the highest confidence
pred, sure = probs.argmax(1), probs.max(1)
fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.9))
shown = 0
for (a, b), _ in pairs.most_common():
    wrong = np.flatnonzero(((y == a) & (pred == b)) | ((y == b) & (pred == a)))
    if len(wrong) == 0:
        continue
    i = wrong[sure[wrong].argmax()]
    ax = axes.flat[shown]
    ax.imshow(Image.open(ROOT / "data/png256" / rows[i]["path"]), cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"True: {names[y[i]]}\nPredicted: {names[pred[i]]}", fontsize=6.5, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#cccccc")
    shown += 1
    if shown == axes.size:
        break
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
for ending in ("pdf", "png"):
    fig.savefig(ROOT / f"figures/confusions.{ending}", dpi=300, bbox_inches="tight")
print("Saved figures/confusions")