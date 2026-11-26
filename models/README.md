# Model weights

The trained weights are not stored in Git (each file is about 127 MB, above GitHub's 100 MB limit).
Place these three files in this folder:

| File | Detects | Trained on | Input size |
|---|---|---|---|
| `people.pt` | People seen from above (colour camera) | Aerial crowds, streets and snow scenes | 800 px |
| `body_parts.pt` | Head, upper limbs, lower limbs, half body, full body in rubble | Disaster victim images | 640 px |
| `thermal.pt` | People in thermal footage | HIT-UAV + drone thermal person images | 640 px |

All three are RF-DETR Small checkpoints exported from Roboflow. Class ids start at 1
(0 is the dataset super-category); the class maps live in `rescue_core.py`.
