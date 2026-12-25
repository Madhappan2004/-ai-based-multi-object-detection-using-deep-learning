"""
evaluate.py
-----------
Generates per-class Precision, Recall, F1-Score and AP@0.50
(reproducing Table 2 of the paper) plus overall metrics (Table 1),
and saves a confusion matrix + PR curve.

Usage:
    python evaluate.py --weights runs/detect/multi_object_yolo11l/weights/best.pt --data dataset/data.yaml
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data", type=str, default="dataset/data.yaml")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, plots=True, save_json=True)

    names = model.names  # class id -> name

    print("\n=== Table 1: Overall Performance ===")
    print(f"{'Metric':<20}{'Value (%)':>10}")
    print(f"{'Precision':<20}{metrics.box.mp*100:>10.2f}")
    print(f"{'Recall':<20}{metrics.box.mr*100:>10.2f}")
    f1 = 2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr + 1e-9)
    print(f"{'F1-Score':<20}{f1*100:>10.2f}")
    print(f"{'mAP@0.50':<20}{metrics.box.map50*100:>10.2f}")
    print(f"{'mAP@0.50:0.95':<20}{metrics.box.map*100:>10.2f}")

    print("\n=== Table 2: Per-Class Performance ===")
    print(f"{'Class':<12}{'Precision':>10}{'Recall':>10}{'F1':>10}{'AP@0.50':>10}")
    p, r, ap50 = metrics.box.p, metrics.box.r, metrics.box.ap50
    for i, cls_id in enumerate(metrics.box.ap_class_index):
        cls_name = names[int(cls_id)]
        prec = p[i] * 100
        rec = r[i] * 100
        f1_cls = 2 * prec * rec / (prec + rec + 1e-9)
        ap = ap50[i] * 100
        print(f"{cls_name:<12}{prec:>10.2f}{rec:>10.2f}{f1_cls:>10.2f}{ap:>10.2f}")

    print("\nConfusion matrix and PR curves saved under runs/detect/val*/")


if __name__ == "__main__":
    main()
