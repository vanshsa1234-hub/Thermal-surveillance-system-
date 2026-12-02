from pathlib import Path

import cv2
import torch
import time
from ultralytics import YOLO

# Model path
MODEL_PATH = Path(__file__).resolve().parent / "artifacts/best.pt"

# Select device
device = 0 if torch.cuda.is_available() else "cpu"

print("Loading YOLO11s + CBAM model...")

# Load trained model
model = YOLO(MODEL_PATH)

print("Model loaded successfully!")
print("Device:", device)

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam!")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

prev_time = time.time()

print("Starting live detection... Press Q to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Run object detection
    results = model.predict(
        source=frame,
        imgsz=640,
        conf=0.35,
        device=device,
        verbose=False
    )

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    # Calculate FPS
    current_time = time.time()
    fps = 1 / max(current_time - prev_time, 1e-6)
    prev_time = current_time

    # Display FPS
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "YOLO11s + CBAM | Real-Time Detection",
        annotated_frame
    )

    # Exit on Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
