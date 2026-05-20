"""
Snake Detection - Model Training
Uses YOLOv8n trained on custom 2,000-image dataset
"""

from ultralytics import YOLO
import os

# Config
DATA_YAML = "data/dataset.yaml"
MODEL     = "yolov8n.pt"
EPOCHS    = 50
BATCH     = 16
IMG_SIZE  = 640
PROJECT   = "runs/train"
NAME      = "snake_detect"


def train():
    model = YOLO(MODEL)

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMG_SIZE,
        optimizer="SGD",
        augment=True,       # mosaic, HSV shift, horizontal flip
        device="mps",       # Apple Silicon; change to 0 for NVIDIA GPU, or "cpu"
        project=PROJECT,
        name=NAME,
        exist_ok=True,
    )

    print("\n Training complete.")
    print(f" Best model saved to: {PROJECT}/{NAME}/weights/best.pt")
    return results


def evaluate(weights=f"{PROJECT}/{NAME}/weights/best.pt"):
    model = YOLO(weights)
    metrics = model.val()
    print(f"\n mAP@0.5 : {metrics.box.map50:.3f}")
    print(f" Precision: {metrics.box.p[0]:.3f}")
    print(f" Recall   : {metrics.box.r[0]:.3f}")
    return metrics


if __name__ == "__main__":
    train()
    evaluate()
