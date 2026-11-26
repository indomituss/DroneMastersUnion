"""Rescue-drone brain: models, detection, tracking, GPS projection and priority score.

Runs fully offline on the ground-station laptop.
"""
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import supervision as sv
from rfdetr import RFDETRSmall

HERE = Path(__file__).parent

# Roboflow numbers classes alphabetically from 1 (0 = dataset super-category).
MODELS = {
    "people": {"file": "people.pt", "res": 800, "classes": {1: "person"}},
    "body": {"file": "body_parts.pt", "res": 640,
             "classes": {1: "Full-Body", 2: "Half-Body", 3: "Head", 4: "Lower-Limbs", 5: "Upper-Limbs"}},
    "thermal": {"file": "thermal.pt", "res": 640, "classes": {1: "person"}},
}

# Condition points (0-35): partly visible bodies are more likely trapped.
CONDITION = {"Head": 35, "Upper-Limbs": 35, "Lower-Limbs": 35, "Half-Body": 25,
             "Full-Body": 10, "person": 10}
HAZARDS = {"None": 0, "Flood water nearby": 40, "Fire nearby": 50, "Collapsed building": 45, "Landslide": 45}


def load(name):
    cfg = MODELS[name]
    return RFDETRSmall(pretrain_weights=str(HERE / "models" / cfg["file"]), resolution=cfg["res"])


def drop_nested(det: sv.Detections, ios=0.8) -> sv.Detections:
    """Remove a box that sits mostly inside a higher-confidence box (duplicate on one person)."""
    if len(det) < 2:
        return det
    order = np.argsort(-det.confidence)
    keep = []
    xy = det.xyxy
    for i in order:
        a = xy[i]
        area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
        dup = False
        for j in keep:
            b = xy[j]
            iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
            if iw * ih / min(area_a, area_b) > ios:
                dup = True
                break
        if not dup:
            keep.append(i)
    return det[np.array(sorted(keep))]


def detect(model, name, rgb, conf):
    det = model.predict(rgb, threshold=conf)
    det = drop_nested(det.with_nms(threshold=0.5, class_agnostic=True))
    names = MODELS[name]["classes"]
    det.data["label"] = np.array([names.get(int(c), str(int(c))) for c in det.class_id])
    return det


# ---------- simulated drone (replace with ArduPilot telemetry later) ----------
@dataclass
class SimDrone:
    lat0: float = 19.1334   # IIT Bombay
    lon0: float = 72.9133
    alt_m: float = 15.0
    speed: float = 3.0      # m/s
    lane: float = 20.0      # metres between lawnmower lanes
    width: float = 120.0    # metres per lane
    t0: float = field(default_factory=time.time)

    def position(self, t=None):
        d = self.speed * ((t or time.time()) - self.t0)
        lane, along = divmod(d, self.width + self.lane)
        x = along if along <= self.width else self.width
        if int(lane) % 2:
            x = self.width - x
        y = lane * self.lane + max(0.0, along - self.width)
        return offset(self.lat0, self.lon0, x, y)


def offset(lat, lon, east_m, north_m):
    return (lat + north_m / 111_320.0,
            lon + east_m / (111_320.0 * math.cos(math.radians(lat))))


def pixel_to_gps(cx, cy, w, h, lat, lon, alt_m, hfov_deg=66.0):
    """Camera pointing straight down; heading assumed north."""
    gw = 2 * alt_m * math.tan(math.radians(hfov_deg / 2))
    gh = gw * h / w
    return offset(lat, lon, (cx / w - 0.5) * gw, (0.5 - cy / h) * gh)


# ---------- alerts and priority ----------
@dataclass
class Alert:
    key: str
    label: str
    source: str
    conf: float
    lat: float
    lon: float
    first_seen: float
    seen: int = 1
    score: float = 0.0
    level: str = ""
    snapshot: np.ndarray = None


def priority(conf, label, hazard_pts, minutes_since_disaster):
    time_pts = min(15.0, minutes_since_disaster / 8.0)  # 0-15 over two hours
    s = conf * (hazard_pts + CONDITION.get(label, 10) + time_pts)
    level = "RED" if s >= 50 else "ORANGE" if s >= 25 else "YELLOW"
    return round(s, 1), level


class IoUTracker:
    """Minimal tracker: a box keeps its id if it overlaps the same object's last box."""

    def __init__(self, iou=0.3, max_missed=15):
        self.iou, self.max_missed = iou, max_missed
        self.tracks = {}  # id -> [xyxy, missed]
        self.next_id = 1

    @staticmethod
    def _iou(a, b):
        iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = iw * ih
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def update(self, det: sv.Detections) -> sv.Detections:
        ids, used = [], set()
        for box in det.xyxy:
            best, best_iou = None, self.iou
            for tid, (tbox, _) in self.tracks.items():
                if tid in used:
                    continue
                v = self._iou(box, tbox)
                if v > best_iou:
                    best, best_iou = tid, v
            if best is None:
                best = self.next_id
                self.next_id += 1
            self.tracks[best] = [box, 0]
            used.add(best)
            ids.append(best)
        for tid in list(self.tracks):
            if tid not in used:
                self.tracks[tid][1] += 1
                if self.tracks[tid][1] > self.max_missed:
                    del self.tracks[tid]
        det.tracker_id = np.array(ids, dtype=int)
        return det


class AlertBook:
    """Turns per-frame detections into confirmed alerts (seen in >= MIN_SEEN frames)."""
    MIN_SEEN = 3

    def __init__(self):
        self.trackers = {}
        self.alerts: dict[str, Alert] = {}

    def update(self, source, det, frame_bgr, drone_pos, alt_m, hazard_pts, minutes):
        if source not in self.trackers:
            self.trackers[source] = IoUTracker()
        tracked = self.trackers[source].update(det)
        h, w = frame_bgr.shape[:2]
        for xyxy, conf, tid, label in zip(tracked.xyxy, tracked.confidence, tracked.tracker_id,
                                          tracked.data.get("label", ["?"] * len(tracked))):
            key = f"{source}-{tid}"
            cx, cy = (xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2
            lat, lon = pixel_to_gps(cx, cy, w, h, *drone_pos, alt_m)
            a = self.alerts.get(key)
            if a is None:
                a = self.alerts[key] = Alert(key, str(label), source, float(conf), lat, lon, time.time())
            else:
                a.seen += 1
                a.conf = max(a.conf, float(conf))
                a.lat, a.lon = lat, lon
            a.score, a.level = priority(a.conf, a.label, hazard_pts, minutes)
            if a.seen == self.MIN_SEEN:
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                pad = 20
                a.snapshot = frame_bgr[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad].copy()
        return tracked

    def confirmed(self):
        return sorted((a for a in self.alerts.values() if a.seen >= self.MIN_SEEN),
                      key=lambda a: -a.score)
