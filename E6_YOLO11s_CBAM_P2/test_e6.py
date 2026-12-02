import os
from pathlib import Path
import json
import setup_model
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_DATA_YAML = Path.home() / "LLVIP_Research/LLVIP_DWT_Fused/llvip_dwt.yaml"
DATA_YAML = Path(os.environ.get("LLVIP_DATA_YAML", DEFAULT_DATA_YAML)).expanduser().resolve()

BEST_MODEL = Path(os.environ.get("BEST_CHECKPOINT", BASE_DIR / "artifacts/best.pt")).expanduser().resolve()

OUTPUT_DIR = BASE_DIR / "evaluation/E6_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Check checkpoint exists
if not BEST_MODEL.exists():
    raise FileNotFoundError(f"Model not found: {BEST_MODEL}")

print("Loading E6 best model...", flush=True)
model = YOLO(str(BEST_MODEL), task="detect")

print("Evaluating on held-out TEST split...", flush=True)

metrics = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=640,
    batch=4,
    device=0,
    workers=2,
    plots=True,
    project=str(BASE_DIR / "evaluation"),
    name="E6_test",
    exist_ok=True,
    verbose=True
)

box = metrics.box

results = {
    "model": "E6_YOLO11s_CBAM_P2",
    "split": "test",
    "precision": float(box.mp),
    "recall": float(box.mr),
    "mAP50": float(box.map50),
    "mAP50_95": float(box.map),
    "speed": {
        k: float(v) for k, v in metrics.speed.items()
    }
}

with open(OUTPUT_DIR / "test_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n========== E6 TEST RESULTS ==========")
for key, value in results.items():
    print(f"{key}: {value}")

print("\nSaved to:", OUTPUT_DIR / "test_metrics.json")
