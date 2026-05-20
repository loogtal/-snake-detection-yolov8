# 🐍 Snake Detection & Instant Alert System

Real-time snake detection using **YOLOv8** with automated **WhatsApp alerts** via Twilio API.  
Built as a Senior Project at Mahidol University — Department of Industrial Mathematics and Data Science.

-----

## Results

|Trial           |mAP@0.5  |Precision|Recall   |F1 Score |
|----------------|---------|---------|---------|---------|
|1               |0.986    |0.953    |0.947    |0.947    |
|2               |0.991    |0.962    |0.955    |0.958    |
|**3 (deployed)**|**0.993**|**0.976**|**0.967**|**0.971**|

- **Inference speed:** ~12–15 FPS on Apple M3 GPU
- **Detection-to-alert latency:** ~1–2 seconds

-----

## How It Works

```
Webcam feed → YOLOv8n inference → Bounding box overlay
                                         ↓
                              Confidence ≥ 0.20?
                                         ↓ Yes
                              Cooldown elapsed (30s)?
                                         ↓ Yes
                         WhatsApp alert via Twilio API 🚨
```

-----

## Dataset

- **Total images:** 2,000 (640×640 px)
- **Sources:** Self-collected (iPhone 16 Pro Max + realme 8 5G) + Roboflow open dataset
- **Annotation format:** YOLOv8 `.txt` bounding boxes
- **Split:** 80% train / 10% val / 10% test

-----

## Project Structure

```
snake-detection-yolov8/
├── train.py          # Model training (YOLOv8n, 50 epochs, SGD)
├── detect.py         # Real-time webcam detection + bounding box overlay
├── alert.py          # Twilio WhatsApp notification system
├── requirements.txt
└── data/
    └── dataset.yaml  # Dataset config (not included — dataset private)
```

-----

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Set Twilio credentials
export TWILIO_ACCOUNT_SID="your_sid"
export TWILIO_AUTH_TOKEN="your_token"
export TWILIO_FROM="whatsapp:+14155238886"
export ALERT_TO="whatsapp:+66xxxxxxxxx"

# Train (requires dataset)
python train.py

# Run real-time detection (requires trained weights)
python detect.py
```

-----

## Tech Stack

|Component       |Technology            |
|----------------|----------------------|
|Object Detection|YOLOv8n (Ultralytics) |
|Video Processing|OpenCV                |
|Alert System    |Twilio WhatsApp API   |
|Language        |Python 3.11           |
|Hardware        |Apple M3 (MPS backend)|

-----

## Author

**Praeploy Niamnil**  
B.Sc. Industrial Mathematics and Data Science, Mahidol University