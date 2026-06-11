
"""
Train YOLOv8n-CBAM Traffic Sign Detection Model (GTSRB, 43 classes)
"""

import argparse
import os
import torch
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8n-CBAM traffic sign detection model")
    parser.add_argument("--data", type=str, default="data/gtsrb.yaml")
    parser.add_argument("--model", type=str, default="models/yolov8n-cbam.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--name", type=str, default="gtsrb_cbam")
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=0, help="dataloader workers")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device is None or args.device == "auto":
        if torch.cuda.is_available():
            args.device = "cuda:0"
            print(f"  [Device] GPU: {torch.cuda.get_device_name(0)}")
        else:
            args.device = "cpu"
            print("  [Device] No GPU")
    else:
        print(f"  [Device] {args.device}")

    if args.resume:
        model = YOLO(args.resume)
    else:
        model = YOLO(args.model)
        if args.pretrained:
            print("  [Model] Using pretrained")

    print(f"  Epochs: {args.epochs}, Batch: {args.batch}, Workers: {args.workers}")

    model.train(
        data=args.data, epochs=args.epochs, batch=args.batch,
        imgsz=args.imgsz, device=args.device, name=args.name,
        patience=20, lr0=args.lr0, lrf=0.01, optimizer=args.optimizer,
        augment=True, seed=42, warmup_epochs=3,
        workers=args.workers, amp=True, pretrained=args.pretrained,
        val=True, plots=True,
    )


if __name__ == "__main__":
    main()
