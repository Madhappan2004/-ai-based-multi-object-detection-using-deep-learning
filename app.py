"""
app.py
------
Streamlit web app for the Smart Traffic Density & Violation Monitor.

Run locally (from the folder that contains this file and best.pt):
    streamlit run app.py

Modes:
  Image  - detection only (speed needs movement over time)
  Video  - detection + tracking + density + congestion + speed + over-speed log
  Webcam - same full monitor on a live camera
"""

import os
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from traffic_monitor import TrafficMonitor

st.set_page_config(
    page_title="Smart Traffic Density & Violation Monitor | YOLO11l",
    layout="wide",
)

# Two detection models to choose from. On our test video the original
# COCO-pretrained YOLO11l found every car, so it is the default.
MODEL_OPTIONS = {
    "Pretrained YOLO11l (recommended)": {
        "weights": "yolo11l.pt",  # downloads automatically on first use
        "classes": [0, 1, 2, 3, 5, 7],  # person, bicycle, car, motorcycle, bus, truck
    },
    "Our fine-tuned model (best.pt)": {
        "weights": "best.pt",     # must be in the same folder as app.py
        "classes": None,          # best.pt only knows our own 6 classes
    },
}


@st.cache_resource
def load_model(path):
    return YOLO(path)


def main():
    st.title("🚦 Smart Traffic Density & Violation Monitor")
    st.caption(
        "Built on YOLO11l multi-object detection - "
        "Person, Car, Bus, Motorcycle, Bicycle, Truck"
    )

    cfg = {
        "conf": 0.4, "iou": 0.45, "line_y_ratio": 0.6,
        "line_a": 0.45, "line_b": 0.75, "distance_m": 10.0,
        "speed_limit": 80.0, "frame_skip": 2, "imgsz": 640,
    }

    with st.sidebar:
        st.header("Settings")
        model_name = st.selectbox("Detection model", list(MODEL_OPTIONS))
        cfg["weights"] = MODEL_OPTIONS[model_name]["weights"]
        cfg["classes"] = MODEL_OPTIONS[model_name]["classes"]
        cfg["conf"] = st.slider("Confidence threshold", 0.1, 1.0, 0.4, 0.05)
        cfg["iou"] = st.slider("NMS IoU threshold", 0.1, 1.0, 0.45, 0.05)
        mode = st.radio("Input type", ["Image", "Video", "Webcam (live)"])

        if mode in ("Video", "Webcam (live)"):
            st.divider()
            st.subheader("Traffic Monitor Settings")
            cfg["line_y_ratio"] = st.slider(
                "Counting line position", 0.1, 0.9, 0.6, 0.05,
                help="Vehicles are counted when they cross this line.",
            )
            st.caption("Congestion - Low: 0-15/min, Medium: 16-35/min, High: 36+/min")
            cfg["imgsz"] = st.selectbox(
                "Inference size", [640, 480, 320], index=0,
                help="640 is the most accurate (use it on a GPU laptop). 480 or 320 "
                     "run faster on slow laptops, but small or far cars may be missed.",
            )

            st.divider()
            st.subheader("Speed Calibration")
            cfg["line_a"] = st.slider("Speed line A position", 0.1, 0.9, 0.45, 0.05)
            cfg["line_b"] = st.slider("Speed line B position", 0.1, 0.9, 0.75, 0.05)
            cfg["distance_m"] = st.number_input(
                "Real distance between line A and B (meters)",
                min_value=1.0, max_value=200.0, value=10.0, step=0.5,
                help="Measure or estimate this on the real road. Speed depends on it.",
            )
            cfg["speed_limit"] = st.number_input(
                "Speed limit (km/h)", min_value=10.0, max_value=200.0,
                value=80.0, step=5.0,
            )
            if mode == "Video":
                cfg["frame_skip"] = st.slider(
                    "Process every Nth frame", 1, 5, 2,
                    help="Higher = faster on slow laptops, slightly less precise speed.",
                )

    if cfg["weights"] == "best.pt" and not os.path.exists("best.pt"):
        st.error("best.pt not found. Copy it into the same folder as app.py, "
                 "or pick the pretrained model in the sidebar.")
        st.stop()

    model = load_model(cfg["weights"])

    if mode == "Image":
        run_image_mode(model, cfg)
    elif mode == "Video":
        run_video_mode(cfg)
    else:
        run_webcam_mode(cfg)


def lines_are_valid(cfg):
    if abs(cfg["line_a"] - cfg["line_b"]) < 0.05:
        st.error("Speed line A and B are too close. Move them apart in the sidebar.")
        return False
    return True


def make_monitor(cfg):
    return TrafficMonitor(
        cfg["weights"], conf=cfg["conf"], iou=cfg["iou"],
        imgsz=cfg["imgsz"], classes=cfg["classes"],
        line_y_ratio=cfg["line_y_ratio"],
        speed_line_a=cfg["line_a"], speed_line_b=cfg["line_b"],
        distance_m=cfg["distance_m"], speed_limit=cfg["speed_limit"],
    )


def run_image_mode(model, cfg):
    st.write("Image mode: detection only. Upload a video to get density and speed.")
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if not uploaded:
        return

    size_kb = uploaded.size / 1024
    if size_kb < 100:
        st.warning(
            f"This image is only {size_kb:.0f} KB. Very small images can reduce "
            "detection accuracy."
        )
    elif size_kb > 20 * 1024:
        st.warning("This image is over 20 MB. Processing may be slow.")

    image = Image.open(uploaded).convert("RGB")
    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)  # YOLO expects BGR

    col1, col2 = st.columns(2)
    col1.image(image, caption="Original", width="stretch")

    with st.spinner("Running detection..."):
        results = model.predict(bgr, conf=cfg["conf"], iou=cfg["iou"], classes=cfg["classes"])
        annotated = results[0].plot()

    col2.image(annotated, caption="Detected", channels="BGR", width="stretch")
    show_detection_summary(results[0])


def run_video_mode(cfg):
    st.write(
        "Upload a traffic video. The app tracks vehicles, counts them at the "
        "counting line, shows the congestion level and estimates speed between "
        "line A and line B."
    )
    if not lines_are_valid(cfg):
        return

    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if not uploaded:
        return

    size_mb = uploaded.size / (1024 * 1024)
    if size_mb < 2:
        st.warning(
            f"This video is only {size_mb:.1f} MB. Very short or low-quality clips "
            "may give unreliable results."
        )
    elif size_mb > 200:
        st.warning(f"This video is {size_mb:.0f} MB. Large files process slowly on CPU.")

    # Write the upload to disk and CLOSE it before OpenCV opens it
    # (Windows will not allow deleting a file that is still open).
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded.read())
    tfile.close()

    cap = cv2.VideoCapture(tfile.name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration_sec = total_frames / fps if total_frames else 0

    if 0 < duration_sec < 5:
        st.warning("Video is under 5 seconds. Density and speed may be unreliable.")
    elif duration_sec > 180:
        st.warning(
            f"Video is {duration_sec / 60:.1f} minutes long. On a CPU this can take "
            "very long. Consider trimming it."
        )

    monitor = make_monitor(cfg)
    stframe = st.empty()
    stats_placeholder = st.empty()
    progress = st.progress(0.0)
    stop_button = st.button("Stop")

    frame_idx = 0
    last_stats = None
    while cap.isOpened() and not stop_button:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % cfg["frame_skip"] != 0:
            continue

        # Video time, not laptop time: results stay correct on slow machines.
        annotated, last_stats = monitor.process_frame(frame, frame_idx / fps)
        stframe.image(annotated, channels="BGR", width="stretch")
        render_traffic_stats(stats_placeholder, last_stats)
        if total_frames:
            progress.progress(min(frame_idx / total_frames, 1.0))

    cap.release()
    try:
        os.unlink(tfile.name)
    except PermissionError:
        pass  # Windows may hold the file briefly; the OS cleans temp files later

    if last_stats:
        progress.progress(1.0)
        show_video_summary(monitor, last_stats, cfg)


def run_webcam_mode(cfg):
    st.info(
        "Live camera mode runs the same monitor on your camera feed. "
        "For speed, set the real distance between line A and B for your scene."
    )
    if not lines_are_valid(cfg):
        return

    if not st.checkbox("Start live camera monitor"):
        st.caption("Tick the box above to start the live camera feed.")
        return

    monitor = make_monitor(cfg)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not access a camera on this device.")
        return

    stframe = st.empty()
    stats_placeholder = st.empty()
    stop_button = st.button("Stop live monitor")

    while cap.isOpened() and not stop_button:
        ret, frame = cap.read()
        if not ret:
            st.warning("Camera feed lost.")
            break
        annotated, stats = monitor.process_frame(frame)  # real clock for live feed
        stframe.image(annotated, channels="BGR", width="stretch")
        render_traffic_stats(stats_placeholder, stats)

    cap.release()


def render_traffic_stats(placeholder, stats):
    with placeholder.container():
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Vehicles Counted", stats["total_count"])
        c2.metric("Rate (veh/min)", stats["vehicles_per_minute"])
        emoji = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}[stats["congestion_level"]]
        c3.metric("Congestion", f"{emoji} {stats['congestion_level']}")
        avg = stats["avg_speed"]
        c4.metric("Avg Speed", f"{avg} km/h" if avg is not None else "--")
        c5.metric("Over-speed", stats["speeding_count"])


def show_video_summary(monitor, stats, cfg):
    st.success("Processing finished.")
    st.subheader("Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vehicles counted", stats["total_count"])
    c2.metric("Speeds measured", stats["speed_measured"])
    c3.metric("Average speed", f"{stats['avg_speed']} km/h" if stats["avg_speed"] else "--")
    c4.metric("Top speed", f"{stats['max_speed']} km/h" if stats["max_speed"] else "--")

    rows = monitor.violation_rows()
    if rows:
        st.subheader(f"Over-speed vehicles (limit {cfg['speed_limit']:.0f} km/h)")
        st.dataframe(rows, width="stretch")
    else:
        st.write(f"No vehicle crossed the {cfg['speed_limit']:.0f} km/h limit.")

    st.caption(
        "Speeds are approximate. They depend on the real distance entered between "
        "line A and line B and on the camera angle."
    )


def show_detection_summary(result):
    st.subheader("Detection Summary")
    if result.boxes is None or len(result.boxes) == 0:
        st.write("No objects detected.")
        return

    counts = {}
    for cls_id in result.boxes.cls.tolist():
        name = result.names[int(cls_id)]
        counts[name] = counts.get(name, 0) + 1

    cols = st.columns(len(counts))
    for col, (name, count) in zip(cols, counts.items()):
        col.metric(name.capitalize(), count)


if __name__ == "__main__":
    main()
