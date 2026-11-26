"""Headless run of the dashboard loop on the test images (no UI)."""
import time
from pathlib import Path

import cv2

import rescue_core as rc

HERE = Path(__file__).parent
models = {n: rc.load(n) for n in ["people", "body"]}
book, drone = rc.AlertBook(), rc.SimDrone()
t0, frames = time.time(), 0
for f in sorted((HERE / "test_images").glob("*.jpg")):
    img = cv2.imread(str(f))
    for _ in range(4):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for name, m in models.items():
            book.update(name, rc.detect(m, name, rgb, 0.25), img, drone.position(), 15, rc.HAZARDS["Fire nearby"], 30)
        frames += 1
dt = time.time() - t0
alerts = book.confirmed()
print(f"{frames} frames, 2 models, {frames / dt:.1f} FPS, {len(alerts)} confirmed alerts")
for a in alerts[:6]:
    print(f"  {a.level:6} {a.label:12} {a.source:7} score {a.score:5} conf {a.conf:.2f} at {a.lat:.6f},{a.lon:.6f}")
print("levels:", {lvl: sum(a.level == lvl for a in alerts) for lvl in ["RED", "ORANGE", "YELLOW"]})
