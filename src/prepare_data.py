"""Resize the sketches to 256 px and create a fixed 48/16/16 split per class."""
import csv
import random
from pathlib import Path

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/png"
DST = ROOT / "data/png256"
SPLITS = ROOT / "splits"
SIZE, SEED = 256, 42
COUNTS = {"train": 48, "val": 16, "test": 16}

if (SPLITS / "train.csv").exists():
    raise SystemExit("Splits already exist. Delete splits/*.csv only if you really want new ones.")

classes = sorted(p.name for p in SRC.iterdir() if p.is_dir())
assert len(classes) == 250, f"Expected 250 classes, found {len(classes)}"

rng = random.Random(SEED)
rows = {split: [] for split in COUNTS}

for label, name in enumerate(tqdm(classes)):
    files = sorted((SRC / name).glob("*.png"))
    assert len(files) == 80, f"{name}: expected 80 images, found {len(files)}"
    (DST / name).mkdir(parents=True, exist_ok=True)

    for f in files:
        img = Image.open(f).convert("L").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        img.save(DST / name / f.name)

    rng.shuffle(files)
    start = 0
    for split, n in COUNTS.items():
        rows[split] += [(f"{name}/{f.name}", label, name) for f in files[start:start + n]]
        start += n

# No image may appear in two splits
paths = [r[0] for split in rows for r in rows[split]]
assert len(paths) == len(set(paths)) == 20000

SPLITS.mkdir(exist_ok=True)
for split, data in rows.items():
    with open(SPLITS / f"{split}.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "label", "class"])
        writer.writerows(data)
    print(f"{split}: {len(data)} images")

# Preview: 5 x 8 random training sketches at the final size
sheet = Image.new("L", (8 * SIZE, 5 * SIZE), 255)
for i, (path, _, _) in enumerate(random.Random(0).sample(rows["train"], 40)):
    sheet.paste(Image.open(DST / path), ((i % 8) * SIZE, (i // 8) * SIZE))
(ROOT / "figures").mkdir(exist_ok=True)
sheet.save(ROOT / "figures/preview_256.png")
print("Preview saved to figures/preview_256.png")