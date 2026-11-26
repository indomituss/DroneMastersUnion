# Drone Masters Union: Search & Rescue Drone

A ground-station dashboard for an S500 search-and-rescue drone. It scans drone video, finds people
(including partly buried victims and people in thermal footage), ranks them by rescue priority and
marks them on a map. Everything runs offline on the ground-station laptop, with no internet or
cloud service needed.

## What it detects

| Model | Finds | Result |
|---|---|---|
| People from above | People in colour drone video | ~85% of people found on 9 unseen photos from 3 other datasets (143 people) |
| Body parts | Head, upper limbs, lower limbs, half body, full body in rubble | 94.1% mAP50, 90% recall (own test split) |
| Thermal | People in drone thermal footage | 93.7% mAP50 on 402 validation images; 36/37 people found on unseen HIT-UAV test photos. Does not work on ground-level (eye-height) thermal |

All models are RF-DETR Small, trained on Roboflow and run locally with the `rfdetr` library.
Flood, fire and landslide are not detected yet; the danger level of an area is set by the operator.

## Dashboard

- Sources: sample colour photos, sample thermal photos, a video file, or a webcam / capture card
- Live video with detection boxes (blue = people, red = body parts, green = thermal)
- Rescue priority list: an alert is confirmed only after 3+ sightings
- Map of the drone and every confirmed alert
- Close-up snapshots of the top alerts, so a person confirms before rescuers are sent

### Priority score

```
score = confidence × (danger + condition + time)
```

| Part | Points |
|---|---|
| Danger nearby | none 0, flood 40, collapse 45, landslide 45, fire 50 |
| Condition | head or limb only 35, half body 25, full body 10 |
| Time since disaster | 0–15 (grows over two hours) |

`RED` ≥ 50, `ORANGE` ≥ 25, otherwise `YELLOW`.

## How the drone and laptop connect

```
RC controller ──radio──► Receiver ──► Pixhawk (ArduPilot) ──► motors
                                          │
                                   telemetry radio            camera ──video link──┐
                                          ▼                                         ▼
                        Laptop: MAVProxy ─┬─► Mission Planner (flight)     Dashboard (detection,
                                          └─► Dashboard (GPS)              alerts, map)
```

The pilot always flies with the RC controller. The dashboard only watches and suggests; any future
"fly to this alert" command will require a human to confirm, and the pilot can take over at any time
with the mode switch.

## Setup (Windows, NVIDIA GPU)

```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
```

Put the three model files in `models/` (see [models/README.md](models/README.md)).

## Run

Double-click `start_app.bat`. It starts the app in a minimised server window and opens it in its
own Edge window (about 4 seconds). Close the minimised "Rescue Drone server" window to stop the app.
Tip: right-click `start_app.bat` → Send to → Desktop (create shortcut).

```bash
# Dashboard by hand (http://127.0.0.1:8501)
.venv\Scripts\streamlit run app.py --server.address 127.0.0.1

# Single image or video from the command line
.venv\Scripts\python detect.py --model people --source photo.jpg --save
.venv\Scripts\python detect.py --model thermal --source flight.mp4 --save
.venv\Scripts\python detect.py --model body --source 0      # webcam

# Checks
.venv\Scripts\python test_people.py   # people recall on 9 independent images
.venv\Scripts\python test_thermal.py  # thermal model on drone and ground thermal photos
.venv\Scripts\python check_loop.py    # dashboard pipeline without the UI
.venv\Scripts\python check_app.py     # full app test with scanning switched on
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `rescue_core.py` | Model loading, detection, duplicate-box removal, tracking, GPS projection, priority score |
| `detect.py` | Command-line detection on images, videos or a camera |
| `test_people.py` | Independent people-detection test (goal: ≥ 75% found) |
| `check_loop.py` | Runs the dashboard pipeline on the test images |

## Current limits

- GPS is simulated (a lawnmower search path near IIT Bombay) until live ArduPilot telemetry is connected.
- Location assumes a camera pointing straight down with the drone heading north.
- The people model sometimes draws extra boxes; a person confirms each alert.
- Body-parts results are from its own test split, which looks partly synthetic; test on real footage.

## Roadmap

1. Live ArduPilot telemetry (MAVLink via MAVProxy), tested first in the ArduPilot simulator
2. Flood-water detection model
3. "Fly to alert" with operator confirmation (ArduPilot Guided mode)
4. Run on the drone's companion computer (Raspberry Pi 5 / Jetson)

## Data sources

Models were trained and tested with these public Roboflow Universe datasets (CC BY 4.0 unless noted):

- [Fake Victim Disaster](https://universe.roboflow.com/marceliananda-prayogi-sg6lm/fake-victim-disaster): body parts
- [Human Detection](https://universe.roboflow.com/mohammad-mursalin/human-detection-1cpfs): aerial crowds
- [Search and Rescue](https://universe.roboflow.com/ilinsk-univerzita-v-iline/search-and-rescue): aerial people on snow
- [HIT-UAV](https://universe.roboflow.com/ngoa-long/hit-uav-wirgf): drone thermal ([paper](https://arxiv.org/abs/2204.03245))
- [drone-person-thermal](https://universe.roboflow.com/-funbv/drone-person-thermal): drone thermal
- Independent test images: [Search and Rescue (drone-leak)](https://universe.roboflow.com/drone-leak/search-and-rescue-8ywn7), [MSDP Search and rescue](https://universe.roboflow.com/msdp/search-and-rescue-qf8a5), [C2A](https://universe.roboflow.com/csar-uyuis/c2a-npqbj)
