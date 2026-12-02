import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

import torch

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_YAML = Path.home() / "LLVIP_Research/LLVIP_DWT_Fused/llvip_dwt.yaml"
DATA_YAML = Path(os.environ.get("LLVIP_DATA_YAML", DEFAULT_DATA_YAML)).expanduser().resolve()
PRETRAINED = BASE_DIR / "yolo11s.pt"

PROJECT_DIR = BASE_DIR / "runs"
RUN_NAME = "E5_YOLO11s_CBAM_Detect"
RUN_DIR = PROJECT_DIR / RUN_NAME
WEIGHTS_DIR = RUN_DIR / "weights"
TIME_FILE = RUN_DIR / "training_time.json"

RESUME = os.getenv("RESUME", "0") == "1"
DRY_RUN = os.getenv("DRY_RUN", "0") == "1"

EPOCHS = 60
IMGSZ = 640
BATCH = 4

print("\n========== E5 PRE-FLIGHT ==========")

if not DATA_YAML.is_file():
    raise FileNotFoundError(f"Dataset YAML missing: {DATA_YAML}")

if not PRETRAINED.is_file():
    raise FileNotFoundError(f"Pretrained weights missing: {PRETRAINED}")

# Verify dataset splits
for split in ["train", "val", "test"]:
    image_dir = DATA_YAML.parent / "images" / split
    label_dir = DATA_YAML.parent / "labels" / split

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ]
    labels = list(label_dir.glob("*.txt"))

    print(f"{split}: {len(images)} images, {len(labels)} labels")

    if not images or len(images) != len(labels):
        raise RuntimeError(f"Dataset mismatch in {split}")

# Register CBAM parser and build custom model.
# setup_model.model already has pretrained YOLO11s weights loaded.
import setup_model
from ultralytics import YOLO

last_path = WEIGHTS_DIR / "last.pt"

if RESUME:
    if not last_path.is_file():
        raise FileNotFoundError(f"Cannot resume: {last_path} not found")

    print("\nResume checkpoint:", last_path)
    model = YOLO(str(last_path))

else:
    if last_path.exists():
        raise RuntimeError(
            f"Existing checkpoint found: {last_path}\n"
            "Use RESUME=1 to continue the previous run."
        )

    model = setup_model.model
    print("\nFresh YOLO11s + CBAM model prepared.")

# Dry run: model and dataset checks, no GPU required.
if DRY_RUN:
    print("\n========== E5 DRY RUN SUCCESSFUL ==========")
    model.info()
    print("Dataset:", DATA_YAML)
    print("Model YAML:", BASE_DIR / "yolo11s_cbam_detect.yaml")
    print("No training was started.")
    sys.exit(0)

# Actual training requires GPU.
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available. Submit through PBS.")

print("\nGPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
print("PyTorch:", torch.__version__)

# Restore elapsed time when resuming.
previous_elapsed = 0.0

if RESUME and TIME_FILE.exists():
    try:
        previous_elapsed = json.loads(
            TIME_FILE.read_text()
        ).get("elapsed_seconds", 0.0)
    except Exception:
        pass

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

print("\n========== STARTING E5 TRAINING ==========")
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

print("\n========== E5 TRAINING FINISHED ==========")
