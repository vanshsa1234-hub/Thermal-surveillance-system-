from pathlib import Path
import inspect
import yaml
import ultralytics

from ultralytics import YOLO
from ultralytics.nn.modules.conv import CBAM
import ultralytics.nn.tasks as tasks


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

BASE_YAML = (
    Path(ultralytics.__file__).parent
    / "cfg/models/12/yolo12.yaml"
)

CUSTOM_YAML = PROJECT_DIR / "yolo12s_e3_cbam.yaml"


# --------------------------------------------------
# 2. Register CBAM in Ultralytics parser
# --------------------------------------------------

tasks.CBAM = CBAM

source = inspect.getsource(tasks.parse_model)

target = "        if m in base_modules:"

replacement = """        if m is CBAM:
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m in base_modules:"""

assert source.count(target) == 1, (
    "Could not find the expected parser insertion point."
)

patched_source = source.replace(target, replacement)

exec(
    compile(
        patched_source,
        inspect.getsourcefile(tasks),
        "exec"
    ),
    tasks.__dict__
)

print("CBAM parser registered successfully.")


# --------------------------------------------------
# 3. Load original YOLOv12 architecture
# --------------------------------------------------

with open(BASE_YAML, "r") as f:
    config = yaml.safe_load(f)

config["nc"] = 1
config["scale"] = "s"

head = config["head"]

assert head[-1][2] == "Detect", "Detect layer not found."
assert head[-1][0] == [14, 17, 20], (
    "Unexpected YOLOv12 layer indices."
)


# --------------------------------------------------
# 4. Insert CBAM before Detect
# --------------------------------------------------

# CBAM receives output from layer 20 (P5).
head.insert(-1, [-1, 1, "CBAM", [7]])

# Detect now receives P3, P4 and CBAM-refined P5.
head[-1][0] = [14, 17, 21]


# --------------------------------------------------
# 5. Save custom architecture
# --------------------------------------------------

with open(CUSTOM_YAML, "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)

print("\nCustom architecture saved:")
print(CUSTOM_YAML)


# --------------------------------------------------
# 6. Build model and validate architecture
# --------------------------------------------------

model = YOLO(str(CUSTOM_YAML), task="detect")

print("\nModel architecture:")
model.info()

print("\nModel setup completed successfully.")
print("Classes:", model.model.yaml["nc"])
print("Scale:", model.model.yaml["scale"])
print("CBAM layer:", model.model.model[21])
