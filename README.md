# AI-Based Multi-Object Detection using Deep Learning (YOLO11l)

Implementation companion to the IEEE paper *"To Develop an Intelligent System for
AI-Based Multi-Object Detection Using Deep Learning Models"*.

**Authors:** Srisanjay M, Janani K, Madhappan S, Arul Rojini J

**Institution:** JCT College of Engineering and Technology, Coimbatore

## Overview

A real-time multi-object detection system built on the YOLO11l architecture,
detecting six classes: **Person, Car, Bus, Motorcycle, Bicycle, Truck**.
The pipeline covers dataset preparation, training with augmentation,
evaluation (Precision, Recall, F1-Score, mAP), and deployment via a
Streamlit web app for image, video, and webcam inference.

## Project Structure

```
multi-object-detection/
├── notebooks/
│   └── train_on_colab.ipynb      # Run this on Google Colab (free GPU)
├── scripts/
│   ├── prepare_dataset.py        # Downloads & converts COCO subset to YOLO format
│   ├── train.py                  # Fine-tunes YOLO11l
│   └── evaluate.py               # Reproduces Table 1 & Table 2 metrics from the paper
├── app/
│   └── app.py                    # Streamlit demo (image / video / webcam)
├── requirements.txt
└── README.md
```

## Quick Start (Google Colab — recommended)

1. Open `notebooks/train_on_colab.ipynb` in Google Colab.
2. Runtime → Change runtime type → **GPU (T4)**.
3. Upload the `scripts/` folder into your Colab session (or Google Drive project folder).
4. Run all cells in order:
   - Install dependencies
   - Prepare dataset (COCO subset, 6 classes)
   - Train YOLO11l (~100 epochs)
   - Evaluate (reproduces the paper's Table 1 and Table 2)
5. Download `best.pt` from `runs/detect/multi_object_yolo11l/weights/`.

## Running the Demo App Locally

```bash
cd app
pip install -r ../requirements.txt
# copy your trained best.pt into this folder
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).
Upload an image or video, or use your webcam, and see live bounding-box
detections with confidence scores.

## Reproducing Paper Results

| Metric | Paper (Table 1) | Your Run |
|---|---|---|
| Precision | 96.42% | *(fill after training)* |
| Recall | 95.31% | |
| F1-Score | 95.86% | |
| mAP@0.50 | 97.18% | |
| mAP@0.50:0.95 | 89.74% | |
| Inference Speed | 61 FPS | |

Run `scripts/evaluate.py` after training to auto-fill these numbers, plus
the per-class breakdown from Table 2 (Person, Car, Bus, Motorcycle,
Bicycle, Truck).

## Phase 3: Tracking + Density Counter + Congestion Classifier

`app/traffic_monitor.py` adds a traffic-monitoring layer on top of raw
detection:

- **Tracking** — uses Ultralytics' built-in ByteTrack (`model.track(...)`)
  so each vehicle keeps a persistent ID across frames instead of being
  re-detected from scratch every frame.
- **Line Counter** — a virtual horizontal line is drawn on the frame
  (adjustable via the "Counting line position" slider in the app). A
  vehicle is counted once, the first time its tracked center crosses
  that line — the track ID prevents double-counting.
- **Congestion Classifier** — converts a rolling vehicles-per-minute
  rate into Low / Medium / High:

  | Vehicles/min | Level |
  |---|---|
  | 0–15 | 🟢 Low |
  | 16–35 | 🟡 Medium |
  | 36+ | 🔴 High |

  (Thresholds are defined in `CONGESTION_THRESHOLDS` in `traffic_monitor.py`
  — tune them once you've tested on real footage.)

Test it standalone on a video file before wiring it into the app:

```bash
cd app
python traffic_monitor.py --weights best.pt --source traffic_sample.mp4 --output annotated.mp4
```

This prints live stats every 30 frames and saves an annotated video with
the counting line, running total, rate, and congestion level overlaid.

The Streamlit app (`app.py`) already uses this module for both **Video**
and **Webcam (live)** modes — Image mode stays detection-only, since
density/congestion need movement over time.

## Methodology Mapping (Paper → Code)

| Paper Section | Implementation |
|---|---|
| III-A Data Analysis | `prepare_dataset.py` — class-filtered COCO subset, train/val/test split |
| III-B Preprocessing & Augmentation | `train.py` — flip, rotation, scaling, translation, brightness, mosaic (via Ultralytics hyperparameters) |
| III-C Model Configuration & Training | `train.py` — YOLO11l backbone/neck/head, backprop optimization |
| III-D Detection & Localization | `evaluate.py` / `app.py` — NMS-filtered inference |
| III-E Performance Evaluation | `evaluate.py` — Precision, Recall, F1, mAP |
| III-F Deployment | `app/app.py` — Streamlit real-time image/video/webcam interface |

## Future Work (as noted in the paper's Conclusion)

- Object tracking across video frames
- Transformer-based detection heads (attention mechanisms)
- Edge deployment (Jetson Nano / Raspberry Pi with quantized model)
- Instance segmentation and domain adaptation

## Citation

If referencing this work, cite the associated IEEE paper by
Srisanjay M, Janani K, Madhappan S, Arul Rojini J, and Prof. K. Malarvizhi,
JCT College of Engineering and Technology.
