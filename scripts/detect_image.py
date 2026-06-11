
"""
Image traffic sign detection

Usage:
    python scripts/detect_image.py --source image.jpg
    python scripts/detect_image.py --source data/gtsrb_yolo/images/val/ --output results/
    python scripts/detect_image.py --source image.jpg --model runs/detect/gtsrb_cbam/weights/best.pt
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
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


def draw_and_save(image, results, class_names, output_path, show=False):
    img = image.copy()
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = class_names[cls] if cls < len(class_names) else f"Class {cls}"
            text = f"{label} {conf:.2f}"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), (0, 255, 0), -1)
            cv2.putText(img, text, (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

    cv2.imwrite(output_path, img)
    print(f"  [Save] {output_path}")

    if show:
        cv2.imshow("Detection Result", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Image traffic sign detection")
    parser.add_argument("--source", type=str, required=True,
                        help="Input image path or directory")
    parser.add_argument("--model", type=str, default=None,
                        help="Model weights (default: auto-find latest best.pt)")
    parser.add_argument("--output", type=str, default="results",
                        help="Output directory (default: results/)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size (default: 640)")
    parser.add_argument("--show", action="store_true",
                        help="Show result window")
    args = parser.parse_args()

    model_path = args.model
    if model_path is None:
        model_path = find_best_model()

    if model_path and os.path.exists(model_path):
        print(f"  [Model] Loading trained weights: {model_path}")
        model = YOLO(model_path)
    else:
        yaml_path = "models/yolov8n-cbam.yaml"
        if not os.path.exists(yaml_path):
            print("[Error] Model config not found")
            sys.exit(1)
        print(f"  [Model] No trained weights, using untrained config: {yaml_path}")
        print("  [Model] WARNING: Results will be inaccurate. Train first: python train.py")
        model = YOLO(yaml_path)

    class_names = list(model.names.values()) if model.names else GTSRB_CLASSES

    source = args.source
    os.makedirs(args.output, exist_ok=True)

    if os.path.isdir(source):
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".ppm")
        files = sorted([
            p for p in Path(source).iterdir()
            if p.suffix.lower() in exts and p.is_file()
        ])
        if not files:
            print(f"[Error] No image files found in: {source}")
            sys.exit(1)
        print(f"  [Input] Found {len(files)} images, processing...")
        for fp in files:
            img = cv2.imread(str(fp))
            if img is None:
                print(f"  [Skip] Cannot read: {fp.name}")
                continue
            results = model(img, imgsz=args.imgsz, conf=args.conf, verbose=False)
            out_name = f"{fp.stem}_detected{fp.suffix}"
            out_path = os.path.join(args.output, out_name)
            draw_and_save(img, results, class_names, out_path, show=args.show)
        print(f"\n  All results saved to: {os.path.abspath(args.output)}")
    else:
        if not os.path.exists(source):
            print(f"[Error] File not found: {source}")
            sys.exit(1)
        img = cv2.imread(source)
        if img is None:
            print(f"[Error] Cannot read image: {source}")
            sys.exit(1)
        results = model(img, imgsz=args.imgsz, conf=args.conf, verbose=False)
        out_path = os.path.join(args.output, f"detected_{Path(source).name}")
        draw_and_save(img, results, class_names, out_path, show=args.show)
        print(f"\n  Detection complete: {out_path}")


if __name__ == "__main__":
    main()
