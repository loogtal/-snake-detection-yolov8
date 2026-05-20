"""
Snake Detection - Real-Time Webcam Inference
Streams webcam feed through YOLOv8, draws bounding boxes,
and triggers WhatsApp alerts via Twilio when a snake is detected.
"""

import cv2
import time
from ultralytics import YOLO
from alert import send_whatsapp_alert

# Config
WEIGHTS       = "runs/train/snake_detect/weights/best.pt"
CONF_THRESH   = 0.20          # minimum confidence to count as detection
ALERT_COOLDOWN = 30           # seconds between repeated alerts
CAM_INDEX     = 0
INPUT_SIZE    = 640


def run():
    model = YOLO(WEIGHTS)
    cap   = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_alert = 0
    print("Starting real-time detection. Press 'q' to quit.\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, imgsz=INPUT_SIZE, conf=CONF_THRESH, verbose=False)
        detections = results[0].boxes

        if len(detections):
            # Draw bounding boxes
            for box in detections:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 80, 0), 2)
                cv2.putText(
                    frame, f"snake {conf:.2f}",
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 80, 0), 2
                )

            # Send alert with cooldown
            now = time.time()
            if now - last_alert >= ALERT_COOLDOWN:
                send_whatsapp_alert()
                last_alert = now
                print(f"[{time.strftime('%H:%M:%S')}] Snake detected — alert sent.")

        cv2.imshow("Snake Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
