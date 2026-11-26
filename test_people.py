"""Independent people test: 9 images from 3 datasets the model never trained on.

Counts found people per image against the labelled count. min(found, labelled)
is used so extra boxes can't inflate the score; check the saved images by eye.
"""
from pathlib import Path

import cv2
import supervision as sv

from detect import load_model

HERE = Path(__file__).parent
IMAGES = HERE / "test_images"
LABELLED = {  # people labelled in each source dataset
    "leak1": 3, "leak2": 3, "leak3": 3,
    "msdp1": 13, "msdp2": 43, "msdp3": 12, "msdp4": 10,
    "c2a1": 26, "c2a2": 30,
}
CONF = 0.25

model, names = load_model("people")
out_dir = HERE / "test_results"
out_dir.mkdir(exist_ok=True)
box = sv.BoxAnnotator(thickness=2)

total_lab = total_hit = 0
print(f"{'image':8} {'labelled':>8} {'found':>6}")
for name, labelled in LABELLED.items():
    img = cv2.imread(str(IMAGES / f"{name}.jpg"))
    det = model.predict(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), threshold=CONF)
    det = det.with_nms(threshold=0.5, class_agnostic=True)  # drop duplicate boxes on one person
    found = len(det)
    total_lab += labelled
    total_hit += min(found, labelled)
    print(f"{name:8} {labelled:>8} {found:>6}")
    cv2.imwrite(str(out_dir / f"{name}.jpg"), box.annotate(img.copy(), det))

pct = 100 * total_hit / total_lab
print(f"\nfound about {total_hit}/{total_lab} = {pct:.0f}%  ->  {'PASS' if pct >= 75 else 'FAIL'} (goal 75%)")
