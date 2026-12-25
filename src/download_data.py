"""Download TU-Berlin Sketches, remove exact duplicates, save one folder per class."""
import hashlib
import io
from collections import Counter
from pathlib import Path

from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

OUT = Path("data/png")

ds = load_dataset("kmewhort/tu-berlin-png")
names = ds["train"].features["label"].names

seen = {}  # pixel hash -> label
counts, duplicates, conflicts = Counter(), Counter(), []

for split in ds:
    # decode=False gives the original PNG bytes, so nothing is re-compressed
    for row in tqdm(ds[split].cast_column("image", HFImage(decode=False)), desc=split):
        raw, label = row["image"]["bytes"], row["label"]
        img = Image.open(io.BytesIO(raw)).convert("L")
        key = hashlib.sha256(str(img.size).encode() + img.tobytes()).hexdigest()

        if key in seen:
            duplicates[names[label]] += 1
            if seen[key] != label:
                conflicts.append((names[seen[key]], names[label]))
            continue

        seen[key] = label
        folder = OUT / names[label].replace("/", "-")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{key[:16]}.png").write_bytes(raw)
        counts[names[label]] += 1

print("Unique images:", sum(counts.values()))
print("Classes:", len(counts))
print("Duplicates removed:", dict(duplicates))
print("Same image, different label:", conflicts)
print("Classes without exactly 80 images:",
      {k: v for k, v in counts.items() if v != 80})