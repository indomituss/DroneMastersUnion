"""Thermal model check on drone and ground thermal photos; saves annotated images."""
from pathlib import Path

import cv2
import supervision as sv

import rescue_core as rc

HERE = Path(__file__).parent
IMAGES = HERE / "thermal_test"
OUT = HERE / "thermal_results"
LABELLED = {  # people labelled in the source datasets
    "hit_test1": 12, "hit_test2": 25,          # HIT-UAV test split (not trained on)
    "drone_thermal1": 18, "drone_thermal2": 18,  # drone-person-thermal (may be in training)
    "ground1": 3, "ground2": 2, "ground3": 1,    # ground-level thermal, never trained on
}

model = rc.load("thermal")
OUT.mkdir(exist_ok=True)
box, txt = sv.BoxAnnotator(thickness=2, color=sv.Color.from_hex("#00ff66")), sv.LabelAnnotator(text_scale=0.4)
hit = total = 0
print(f"{'image':15} {'labelled':>8} {'found':>6}")
for name, lab in LABELLED.items():
    img = cv2.imread(str(IMAGES / f"{name}.jpg"))
    det = rc.detect(model, "thermal", cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 0.25)
    out = txt.annotate(box.annotate(img.copy(), det), det, [f"{c:.2f}" for c in det.confidence])
    cv2.imwrite(str(OUT / f"{name}.jpg"), out)
    hit += min(len(det), lab)
    total += lab
    print(f"{name:15} {lab:>8} {len(det):>6}")
print(f"\nfound about {hit}/{total} = {100 * hit / total:.0f}%")
