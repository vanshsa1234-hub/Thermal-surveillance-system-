import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

import torch
from ultralytics import YOLO

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_YAML = Path.home() / "LLVIP_Research/LLVIP_DWT_Fused/llvip_dwt.yaml"
DATA_YAML = Path(os.environ.get("LLVIP_DATA_YAML", DEFAULT_DATA_YAML)).expanduser().resolve()
PRETRAINED = BASE_DIR / "yolo12s.pt"

PROJECT_DIR = BASE_DIR / "runs"
RUN_NAME = "E3_YOLOv12_CBAM_Neck"
RUN_DIR = PROJECT_DIR / RUN_NAME
WEIGHTS_DIR = RUN_DIR / "weights"

RESUME = os.getenv("RESUME", "0") == "1"
DRY_RUN = os.getenv("DRY_RUN", "0") == "1"

EPOCHS = 60
IMGSZ = 640
BATCH = 4

# --------------------------------------------------
# 2. Validation
# --------------------------------------------------

print("\n========== E3 PRE-FLIGHT ==========")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
print("PyTorch:", torch.__version__)

if not DATA_YAML.is_file():
    raise FileNotFoundError(f"Dataset YAML missing: {DATA_YAML}")

if not PRETRAINED.is_file():
    raise FileNotFoundError(f"Pretrained weights missing: {PRETRAINED}")

# Verify image and label counts
for split in ["train", "val", "test"]:
    image_dir = DATA_YAML.parent / "images" / split
    label_dir = DATA_YAML.parent / "labels" / split

    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Missing dataset split: {split}")

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ]
    labels = list(label_dir.glob("*.txt"))

    print(f"{split}: {len(images)} images, {len(labels)} labels")

    if len(images) != len(labels):
        raise RuntimeError(f"Image/label count mismatch in {split}")

# 3. Register custom CBAM parser and build architecture
# --------------------------------------------------

import setup_model

if RESUME:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    last_path = WEIGHTS_DIR / "last.pt"

    print("Resuming from:", last_path)
    model = YOLO(str(last_path))

else:
    last_path = WEIGHTS_DIR / "last.pt"

    if last_path.exists():
        raise RuntimeError(
            "An existing last.pt was found. "
            "Use RESUME=1 to resume instead of overwriting."
        )

    model = setup_model.model
    model.load(str(PRETRAINED))

    print("Pretrained YOLOv12s weights loaded.")

# --------------------------------------------------
# 4. Dry-run mode
# --------------------------------------------------

if DRY_RUN:
    print("\nDRY RUN SUCCESSFUL")
    print("Model:", BASE_DIR / "yolo12s_e3_cbam.yaml")
    model.info()
    print("No training was started.")
    sys.exit(0)

# --------------------------------------------------
# 7. Training time tracking
# --------------------------------------------------

TIME_FILE = RUN_DIR / "training_time.json"

previous_elapsed = 0.0

if RESUME and TIME_FILE.exists():
    try:
        previous_elapsed = json.loads(
            TIME_FILE.read_text()
        ).get("elapsed_seconds", 0.0)
    except Exception:
        previous_elapsed = 0.0

process_start = time.time()

def track_training_time(trainer):
    elapsed = previous_elapsed + (time.time() - process_start)
    completed = trainer.epoch + 1
    total_epochs = trainer.epochs

    average = elapsed / completed
    remaining = max(0, total_epochs - completed)
    eta = average * remaining

    data = {
        "completed_epochs": completed,
        "total_epochs": total_epochs,
        "elapsed_seconds": round(elapsed, 2),
        "average_epoch_seconds": round(average, 2),
        "estimated_remaining_seconds": round(eta, 2),
        "updated_at": datetime.now().astimezone().isoformat()
    }

    TIME_FILE.parent.mkdir(parents=True, exist_ok=True)

    temp_file = TIME_FILE.with_suffix(".tmp")
    temp_file.write_text(json.dumps(data, indent=4))
    temp_file.replace(TIME_FILE)

    print(
        f"\nEpoch {completed}/{total_epochs} | "
        f"Elapsed: {elapsed / 3600:.2f} hours | "
        f"Estimated remaining: {eta / 3600:.2f} hours",
        flush=True
    )


model.add_callback("on_fit_epoch_end", track_training_time)

# --------------------------------------------------
# 8. Start or resume training
# --------------------------------------------------

print("\n========== STARTING E3 TRAINING ==========")
print("Resume:", RESUME)
print("Dataset:", DATA_YAML)
print("Run directory:", RUN_DIR)
print("Epochs:", EPOCHS)
print("Image size:", IMGSZ)
print("Batch size:", BATCH)

if RESUME:
    results = model.train(resume=True)

else:
    results = model.train(
        data=str(DATA_YAML),

        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,

        device=0,
        workers=2,

        optimizer="AdamW",
        lr0=0.001,
        patience=15,

        amp=True,
        cache=False,
        cos_lr=True,
        close_mosaic=10,

        seed=42,
        deterministic=True,

        save=True,
        save_period=1,

        plots=True,
        verbose=True,

        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=True
    )

print("\n========== E3 TRAINING FINISHED ==========")
