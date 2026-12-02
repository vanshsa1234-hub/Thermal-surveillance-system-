from pathlib import Path
import inspect

from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
from ultralytics.nn.modules.conv import CBAM

BASE_DIR = Path(__file__).resolve().parent
MODEL_YAML = BASE_DIR / "yolo11s_cbam_detect.yaml"
WEIGHTS = BASE_DIR / "yolo11s.pt"

# Make CBAM available to the parser's global namespace.
original_parse_model = tasks.parse_model
source = inspect.getsource(original_parse_model)

needle = (
    "        elif m is AIFI:\n"
    "            args = [ch[f], *args]\n"
)

replacement = (
    "        elif m is CBAM:\n"
    "            c2 = ch[f]\n"
    "            args = [c2, *args]\n"
    "        elif m is AIFI:\n"
    "            args = [ch[f], *args]\n"
)

if source.count(needle) != 1:
    raise RuntimeError("Could not find the expected AIFI parser branch.")

source = source.replace(needle, replacement, 1)

namespace = original_parse_model.__globals__.copy()
namespace["CBAM"] = CBAM

exec(
    compile(source, "<custom_parse_model>", "exec"),
    namespace
)

tasks.parse_model = namespace["parse_model"]

print("CBAM registered with a dedicated parser branch.")

print("\nBuilding YOLO11s + CBAM Detection Head...")
model = YOLO(str(MODEL_YAML), task="detect")

print("\nLoading pretrained YOLO11s weights...")
model.load(str(WEIGHTS))

print("\nCBAM layers:")
for i, layer in enumerate(model.model.model):
    if isinstance(layer, CBAM):
        print(f"Layer {i}: {layer}")

print("\nModel information:")
model.info()

print("\nYOLO11s + CBAM model built successfully.")

import torch

print("\nTesting forward pass on CPU...")
model.model.eval()

with torch.inference_mode():
    dummy_input = torch.zeros(1, 3, 640, 640)
    output = model.model(dummy_input)

print("Forward pass successful.")
print("Output type:", type(output))

if isinstance(output, (tuple, list)):
    for i, item in enumerate(output):
        if isinstance(item, torch.Tensor):
            print(f"Output {i} shape: {tuple(item.shape)}")
