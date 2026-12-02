import os
from pathlib import Path
import setup_model  # Registers the custom CBAM parser

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_DATA_YAML = Path.home() / "LLVIP_Research/LLVIP_DWT_Fused/llvip_dwt.yaml"
DATA_YAML = Path(os.environ.get("LLVIP_DATA_YAML", DEFAULT_DATA_YAML)).expanduser().resolve()
BEST_PT = Path(os.environ.get("BEST_CHECKPOINT", BASE_DIR / "artifacts/best.pt")).expanduser().resolve()

print("Loading best.pt...")
model = YOLO(str(BEST_PT))

print("Starting evaluation on TEST dataset...")

metrics = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=640,
    batch=4,
    device=0,
    workers=2,
    plots=True,
    project=str(BASE_DIR / "runs"),
    name="E3_test_evaluation",
    exist_ok=True
)

print("\nTEST EVALUATION COMPLETED")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
