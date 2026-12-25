"""
train.py
--------
Fine-tunes a YOLO11l model on the prepared 6-class dataset
(person, car, bus, motorcycle, bicycle, truck), matching the
architecture described in the IEEE paper.

Usage (Colab or local with GPU):
    python train.py --data dataset/data.yaml --epochs 100 --batch 16
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="dataset/data.yaml",
                         help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolo11l.pt",
                         help="Pretrained checkpoint to fine-tune from")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="multi_object_yolo11l")
    parser.add_argument("--resume", action="store_true",
                         help="Resume from last checkpoint if training was interrupted")
    args = parser.parse_args()

    # Load pretrained YOLO11l (downloads automatically on first run)
    model = YOLO(args.model)

    # Train — augmentation flags below mirror what the paper describes:
    # horizontal flip, rotation, scaling, translation, brightness, mosaic
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        resume=args.resume,
        patience=20,          # early stopping if val mAP plateaus
        optimizer="auto",
        lr0=0.01,
        cos_lr=True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,   # brightness / color augmentation
        degrees=10.0,          # random rotation
        translate=0.1,         # translation
        scale=0.5,             # scaling
        fliplr=0.5,            # horizontal flip
        mosaic=1.0,            # mosaic augmentation
        save=True,
        save_period=10,        # checkpoint every 10 epochs (survives Colab disconnects)
        val=True,
        plots=True,
    )

    print("\nTraining complete.")
    print("Best weights saved at:", f"{args.project}/{args.name}/weights/best.pt")

    # Run final validation to reproduce Table 1 metrics from the paper
    metrics = model.val()
    print("\n--- Final Validation Metrics ---")
    print(f"Precision:        {metrics.box.mp:.4f}")
    print(f"Recall:           {metrics.box.mr:.4f}")
    print(f"mAP@0.50:         {metrics.box.map50:.4f}")
    print(f"mAP@0.50:0.95:    {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
