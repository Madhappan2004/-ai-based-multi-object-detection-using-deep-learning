"""
traffic_monitor.py
-------------------
Phase 3 + Phase 4 of the Smart Traffic Density & Violation Monitor.

Wraps a trained YOLO model with:
  1. Tracking (ByteTrack via Ultralytics) - every vehicle keeps a unique ID.
  2. Density counter - counts each vehicle once when it crosses a virtual line.
  3. Congestion classifier - vehicles/min -> Low / Medium / High.
  4. Speed estimation - two virtual lines (A and B) a known real distance
     apart. Speed = distance / (time between crossing A and crossing B).
  5. Over-speed log - vehicles above the speed limit are recorded.

All timing uses the VIDEO timestamp (frame number / FPS), not the laptop
clock. So a slow laptop gives the same results as a fast one.

Standalone test on a video file:
    python traffic_monitor.py --weights best.pt --source traffic.mp4 \
        --line_a 0.45 --line_b 0.75 --distance 10 --limit 80
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

# Vehicles per minute: below 16 = Low, 16-35 = Medium, 36 and above = High.
CONGESTION_THRESHOLDS = {
    "Low": (0, 15),
    "Medium": (16, 35),
    "High": (36, float("inf")),
}
_MEDIUM_STARTS_AT = 16
_HIGH_STARTS_AT = 36

CONGESTION_COLORS = {
    "Low": (0, 200, 0),       # green (BGR)
    "Medium": (0, 200, 255),  # amber
    "High": (0, 0, 255),      # red
}

FONT = cv2.FONT_HERSHEY_SIMPLEX


def classify_congestion(vehicles_per_minute: float) -> str:
    """Map a vehicles/min rate to Low / Medium / High."""
    if vehicles_per_minute < _MEDIUM_STARTS_AT:
        return "Low"
    if vehicles_per_minute < _HIGH_STARTS_AT:
        return "Medium"
    return "High"


class LineCounter:
    """Counts each tracked vehicle once, when its center crosses the line."""

    def __init__(self, line_y_ratio: float = 0.6):
        self.line_y_ratio = line_y_ratio
        self.counted_ids = set()
        self.crossing_times = deque()  # video timestamps (seconds)
        self.total_count = 0

    def line_y(self, frame_height: int) -> int:
        return int(frame_height * self.line_y_ratio)

    def update(self, frame_height, track_id, prev_cy, cur_cy, timestamp) -> bool:
        if track_id in self.counted_ids:
            return False
        line_y = self.line_y(frame_height)
        crossed = (prev_cy < line_y <= cur_cy) or (prev_cy > line_y >= cur_cy)
        if crossed:
            self.counted_ids.add(track_id)
            self.total_count += 1
            self.crossing_times.append(timestamp)
            return True
        return False

    def vehicles_per_minute(self, now, start_time, window_seconds=60, min_window=10):
        """
        Rolling rate over the last `window_seconds` of video time. In the
        first seconds of a clip we divide by at least `min_window`, so one
        early car does not show up as a huge rate.
        """
        while self.crossing_times and now - self.crossing_times[0] > window_seconds:
            self.crossing_times.popleft()
        elapsed = max(now - start_time, 0.0)
        effective = max(min(window_seconds, elapsed), min_window)
        return len(self.crossing_times) * 60.0 / effective


class SpeedEstimator:
    """
    Two horizontal lines, A and B, `distance_m` meters apart in real life.
    A vehicle's speed = distance_m / (time at B - time at A), in km/h.
    Works for traffic moving in either direction.
    """

    MIN_TRAVEL_SECONDS = 0.1   # ignore impossible, jittery readings
    MAX_PLAUSIBLE_KMH = 300.0

    def __init__(self, line_a_ratio=0.45, line_b_ratio=0.75,
                 distance_m=10.0, speed_limit_kmh=80.0):
        self.line_a_ratio = line_a_ratio
        self.line_b_ratio = line_b_ratio
        self.distance_m = distance_m
        self.speed_limit = speed_limit_kmh
        self.pass_times = {}   # track_id -> {"A": t, "B": t}
        self.speeds = {}       # track_id -> km/h
        self.violations = []   # dicts: track_id, type, speed, timestamp

    def line_y(self, name: str, frame_height: int) -> int:
        ratio = self.line_a_ratio if name == "A" else self.line_b_ratio
        return int(frame_height * ratio)

    def update(self, frame_height, track_id, cls_name, prev_cy, cur_cy, timestamp):
        if track_id in self.speeds:
            return
        times = self.pass_times.setdefault(track_id, {})
        for name in ("A", "B"):
            y = self.line_y(name, frame_height)
            crossed = (prev_cy < y <= cur_cy) or (prev_cy > y >= cur_cy)
            if crossed and name not in times:
                times[name] = timestamp

        if "A" in times and "B" in times:
            dt = abs(times["B"] - times["A"])
            if dt < self.MIN_TRAVEL_SECONDS:
                return
            kmh = self.distance_m / dt * 3.6
            if kmh > self.MAX_PLAUSIBLE_KMH:
                return
            self.speeds[track_id] = kmh
            if kmh > self.speed_limit:
                self.violations.append({
                    "track_id": int(track_id),
                    "type": cls_name,
                    "speed": kmh,
                    "timestamp": timestamp,
                })


class TrafficMonitor:
    """Runs YOLO + ByteTrack per frame and keeps all monitoring state."""

    def __init__(self, weights_path, conf=0.4, iou=0.45, line_y_ratio=0.6,
                 imgsz=480, speed_line_a=0.45, speed_line_b=0.75,
                 distance_m=10.0, speed_limit=80.0, classes=None):
        self.model = YOLO(weights_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.classes = classes  # optional list of class ids to keep
        self.counter = LineCounter(line_y_ratio=line_y_ratio)
        self.speed = SpeedEstimator(speed_line_a, speed_line_b, distance_m, speed_limit)
        self._prev_centers = {}
        self._t0 = None  # timestamp of the first processed frame

    def process_frame(self, frame: np.ndarray, timestamp=None):
        """
        Process one frame. `timestamp` is the video time in seconds
        (frame_number / fps). For a live camera leave it as None and the
        real clock is used.
        """
        h, w = frame.shape[:2]
        if timestamp is None:
            timestamp = time.time()
        if self._t0 is None:
            self._t0 = timestamp

        results = self.model.track(
            frame, persist=True, conf=self.conf, iou=self.iou,
            tracker="bytetrack.yaml", verbose=False, imgsz=self.imgsz,
            classes=self.classes
        )
        result = results[0]

        visible = []
        new_crossings = 0
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.cpu().numpy().astype(int)
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for box, track_id, cls_id in zip(boxes, track_ids, class_ids):
                x1, y1, x2, y2 = box
                cy = (y1 + y2) / 2
                prev_cy = self._prev_centers.get(track_id, cy)

                if self.counter.update(h, track_id, prev_cy, cy, timestamp):
                    new_crossings += 1
                self.speed.update(h, track_id, result.names[int(cls_id)],
                                  prev_cy, cy, timestamp)

                self._prev_centers[track_id] = cy
                visible.append((track_id, (x1, y1, x2, y2)))

        vpm = self.counter.vehicles_per_minute(timestamp, self._t0)
        congestion = classify_congestion(vpm)

        annotated = result.plot()
        annotated = self._draw_speed_labels(annotated, visible)
        annotated = self._draw_overlay(annotated, h, w, vpm, congestion)

        speeds = list(self.speed.speeds.values())
        stats = {
            "total_count": self.counter.total_count,
            "new_crossings_this_frame": new_crossings,
            "vehicles_per_minute": round(vpm, 1),
            "congestion_level": congestion,
            "speed_measured": len(speeds),
            "avg_speed": round(sum(speeds) / len(speeds), 1) if speeds else None,
            "max_speed": round(max(speeds), 1) if speeds else None,
            "speeding_count": len(self.speed.violations),
            "video_time": round(timestamp - self._t0, 1),
        }
        return annotated, stats

    def violation_rows(self):
        """Over-speed vehicles as table rows (video time relative to start)."""
        t0 = self._t0 or 0.0
        return [
            {
                "Vehicle ID": v["track_id"],
                "Type": v["type"],
                "Speed (km/h)": round(v["speed"], 1),
                "Video time (s)": round(v["timestamp"] - t0, 1),
            }
            for v in self.speed.violations
        ]

    def _draw_speed_labels(self, frame, visible):
        for track_id, (x1, y1, x2, y2) in visible:
            kmh = self.speed.speeds.get(track_id)
            if kmh is None:
                continue
            over = kmh > self.speed.speed_limit
            color = (0, 0, 255) if over else (0, 140, 0)
            text = f"{kmh:.0f} km/h" + (" OVER" if over else "")
            (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 2)
            x, y = int(x1), int(y2)
            cv2.rectangle(frame, (x, y), (x + tw + 8, y + th + 8), color, -1)
            cv2.putText(frame, text, (x + 4, y + th + 3), FONT, 0.5,
                        (255, 255, 255), 2)
        return frame

    def _draw_overlay(self, frame, h, w, vpm, congestion):
        color = CONGESTION_COLORS[congestion]

        # Counting line (colored by congestion level)
        count_y = self.counter.line_y(h)
        cv2.line(frame, (0, count_y), (w, count_y), color, 2)

        # Speed lines A and B
        for name, line_color in (("A", (0, 255, 255)), ("B", (0, 165, 255))):
            y = self.speed.line_y(name, h)
            cv2.line(frame, (0, y), (w, y), line_color, 2)
            cv2.putText(frame, f"Speed line {name}", (w - 150, y - 6),
                        FONT, 0.5, line_color, 2)

        # Stats panel
        cv2.rectangle(frame, (10, 10), (340, 135), (30, 30, 30), -1)
        avg = self.speed.speeds
        avg_text = (f"{sum(avg.values()) / len(avg):.0f} km/h" if avg else "--")
        lines = [
            (f"Total Count: {self.counter.total_count}", (255, 255, 255)),
            (f"Rate: {vpm:.1f} veh/min", (255, 255, 255)),
            (f"Congestion: {congestion}", color),
            (f"Avg Speed: {avg_text}", (255, 255, 255)),
            (f"Over-speed: {len(self.speed.violations)}",
             (0, 0, 255) if self.speed.violations else (255, 255, 255)),
        ]
        for i, (text, text_color) in enumerate(lines):
            cv2.putText(frame, text, (20, 35 + i * 22), FONT, 0.6, text_color, 2)
        return frame

    def reset(self):
        self.counter = LineCounter(line_y_ratio=self.counter.line_y_ratio)
        self.speed = SpeedEstimator(
            self.speed.line_a_ratio, self.speed.line_b_ratio,
            self.speed.distance_m, self.speed.speed_limit,
        )
        self._prev_centers = {}
        self._t0 = None


def run_on_video(weights_path, source_path, output_path="output_annotated.mp4",
                 line_y_ratio=0.6, conf=0.4, line_a=0.45, line_b=0.75,
                 distance_m=10.0, speed_limit=80.0, frame_skip=1,
                 imgsz=640, classes=None):
    monitor = TrafficMonitor(
        weights_path, conf=conf, line_y_ratio=line_y_ratio,
        speed_line_a=line_a, speed_line_b=line_b,
        distance_m=distance_m, speed_limit=speed_limit,
        imgsz=imgsz, classes=classes,
    )

    cap = cv2.VideoCapture(source_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_idx = 0
    last_annotated = None
    stats = None
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % frame_skip == 0:
            last_annotated, stats = monitor.process_frame(frame, frame_idx / fps)
        writer.write(last_annotated if last_annotated is not None else frame)

        if stats and frame_idx % 30 == 0:
            print(f"t={stats['video_time']}s | Total: {stats['total_count']} | "
                  f"Rate: {stats['vehicles_per_minute']} veh/min | "
                  f"{stats['congestion_level']} | Avg speed: {stats['avg_speed']}")

    cap.release()
    writer.release()
    print(f"\nDone. Annotated video: {output_path}")
    print(f"Total counted: {monitor.counter.total_count}")
    print(f"Speeds measured: {len(monitor.speed.speeds)}")
    for row in monitor.violation_rows():
        print("OVER-SPEED:", row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="Path to video file")
    parser.add_argument("--output", default="output_annotated.mp4")
    parser.add_argument("--line_y_ratio", type=float, default=0.6)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--line_a", type=float, default=0.45)
    parser.add_argument("--line_b", type=float, default=0.75)
    parser.add_argument("--distance", type=float, default=10.0,
                        help="Real distance in meters between line A and line B")
    parser.add_argument("--limit", type=float, default=80.0, help="Speed limit km/h")
    parser.add_argument("--skip", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--classes", type=lambda v: [int(x) for x in v.split(",")],
                        default=None,
                        help="Comma separated class ids to keep, e.g. 0,1,2,3,5,7")
    args = parser.parse_args()

    run_on_video(args.weights, args.source, args.output, args.line_y_ratio,
                 args.conf, args.line_a, args.line_b, args.distance,
                 args.limit, args.skip, args.imgsz, args.classes)
