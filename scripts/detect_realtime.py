
"""
Real-time traffic sign detection - trained YOLOv8n-CBAM model

Supports: webcam / video file

Usage:
    python scripts/detect_realtime.py
    python scripts/detect_realtime.py --source video.mp4
    python scripts/detect_realtime.py --model runs/detect/gtsrb_cbam/weights/best.pt
    python scripts/detect_realtime.py --model runs/detect/gtsrb_cbam/weights/best.pt --no-clahe
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


GTSRB_CLASSES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End of speed limit 80", "Speed limit 100",
    "Speed limit 120", "No passing", "No passing for vehicles over 3.5t",
    "Right-of-way at next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5t prohibited", "No entry",
    "General caution", "Dangerous curve left", "Dangerous curve right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5t",
]


def find_best_model():
    """Find the best.pt from the latest training run."""
    runs_dir = Path("runs/detect")
    if not runs_dir.exists():
        return None
    candidates = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith("gtsrb_cbam")],
        key=lambda d: d.name, reverse=True,
    )
    for c in candidates:
        bp = c / "weights" / "best.pt"
        if bp.exists():
            return str(bp)
    return None


def draw_detections(frame, results, class_names):
    """Draw bounding boxes and labels on the frame."""
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = class_names[cls] if cls < len(class_names) else f"Class {cls}"
            text = f"{label} {conf:.2f}"

            color = (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, text, (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return frame


def preprocess_clahe(frame):
    """CLAHE contrast enhancement for low-light scenes."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time traffic sign detection")
    parser.add_argument("--source", type=str, default="0",
                        help="Input source: 0=webcam, or video path (default: 0)")
    parser.add_argument("--model", type=str, default=None,
                        help="Model weights (default: auto-find latest best.pt)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size (default: 640)")
    parser.add_argument("--no-clahe", action="store_true",
                        help="Disable CLAHE preprocessing")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Load model
    model_path = args.model
    if model_path is None:
        model_path = find_best_model()

    if model_path and os.path.exists(model_path):
        print(f"  [Model] Loading trained weights: {model_path}")
        model = YOLO(model_path)
    else:
        yaml_path = "models/yolov8n-cbam.yaml"
        if not os.path.exists(yaml_path):
            print("[Error] Model config not found: models/yolov8n-cbam.yaml")
            sys.exit(1)
        print(f"  [Model] No trained weights found, using untrained config: {yaml_path}")
        print("  [Model] WARNING: Detection results will be inaccurate. Train first: python train.py")
        model = YOLO(yaml_path)

    class_names = list(model.names.values()) if model.names else GTSRB_CLASSES
    print(f"  [Model] Classes: {len(class_names)}")

    # 2. Open video source
    source = args.source
    cap = cv2.VideoCapture(0 if source == "0" else source)
    if not cap.isOpened():
        print(f"[Error] Cannot open video source: {source}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    source_name = "Webcam" if source == "0" else source
    print(f"  [Source] {source_name}")
    print(f"  [Control] Press 'q' to quit | Press 's' to save screenshot\n")

    # 3. Main loop
    use_clahe = not args.no_clahe

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Info] Video stream ended")
            break

        processed = preprocess_clahe(frame) if use_clahe else frame

        results = model(processed, imgsz=args.imgsz, conf=args.conf,
                        iou=args.iou, verbose=False)

        frame = draw_detections(frame, results, class_names)

        cv2.imshow("Traffic Sign Detection - YOLOv8n-CBAM", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            import datetime
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"screenshot_{ts}.jpg", frame)
            print(f"  [Save] screenshot_{ts}.jpg")

    cap.release()
    cv2.destroyAllWindows()
    print("\n  [Done] Detection stopped")


if __name__ == "__main__":
    main()
