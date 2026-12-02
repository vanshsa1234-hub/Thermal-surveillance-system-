
from pathlib import Path
import random
import shutil

ROOT = Path.home() / "LLVIP_Research" / "LLVIP_DWT_Fused"

TRAIN_IMAGES = ROOT / "images" / "train"
TRAIN_LABELS = ROOT / "labels" / "train"

VAL_IMAGES = ROOT / "images" / "val"
VAL_LABELS = ROOT / "labels" / "val"

SEED = 42
VAL_RATIO = 0.10

# Create validation directories
VAL_IMAGES.mkdir(parents=True, exist_ok=True)
VAL_LABELS.mkdir(parents=True, exist_ok=True)

# Stop if a previous split already exists
if any(VAL_IMAGES.iterdir()) or any(VAL_LABELS.iterdir()):
    raise RuntimeError(
        "Validation directory is not empty. "
        "Check existing files before proceeding."
    )

# Match images and labels using their filenames
images = {
    p.stem: p for p in TRAIN_IMAGES.iterdir()
    if p.is_file()
}

labels = {
    p.stem: p for p in TRAIN_LABELS.iterdir()
    if p.is_file()
}

if set(images) != set(labels):
    raise RuntimeError(
        f"Unmatched files: "
        f"{len(set(images) - set(labels))} images without labels, "
        f"{len(set(labels) - set(images))} labels without images."
    )

# Deterministic 10% split
names = sorted(images)
random.Random(SEED).shuffle(names)

val_count = round(len(names) * VAL_RATIO)
val_names = names[:val_count]

print("Total pairs:", len(names))
print("Moving to validation:", val_count)

# Move matched image-label pairs
for name in val_names:
    shutil.move(str(images[name]), str(VAL_IMAGES / images[name].name))
    shutil.move(str(labels[name]), str(VAL_LABELS / labels[name].name))

print("Validation split created successfully.")
print("Remaining training pairs:", len(list(TRAIN_IMAGES.iterdir())))
print("Validation image count:", len(list(VAL_IMAGES.iterdir())))
print("Validation label count:", len(list(VAL_LABELS.iterdir())))
