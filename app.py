"""Rescue Drone dashboard. Runs fully offline on the ground-station laptop.

Start:  double-click "Rescue Drone" on the desktop, or run start_app.bat
"""
import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import supervision as sv

import rescue_core as rc

HERE = Path(__file__).parent
COLORS = {"RED": "#e5484d", "ORANGE": "#f5a524", "YELLOW": "#f2d13a"}
BOX = {"people": sv.Color.from_hex("#3b82f6"), "body": sv.Color.from_hex("#e5484d"),
       "thermal": sv.Color.from_hex("#22c55e")}
SAMPLES = {"Sample photos (colour)": HERE / "test_images", "Sample photos (thermal)": HERE / "thermal_test"}
MAX_SIDE = 1600  # shrink huge frames (e.g. 4K) for speed

st.set_page_config(page_title="Rescue Drone", page_icon="🚁", layout="wide")


@st.cache_resource(show_spinner="Loading detection models onto the GPU (first time ~20 s)...")
def get_model(name):
    return rc.load(name)


missing = [cfg["file"] for cfg in rc.MODELS.values() if not (HERE / "models" / cfg["file"]).exists()]
if missing:
    st.error(f"Model files missing in the models folder: {', '.join(missing)}")
    st.stop()

# ---------------- sidebar ----------------
st.sidebar.title("🚁 Rescue Drone")
src_kind = st.sidebar.radio("Video source", list(SAMPLES) + ["Video file", "Webcam / capture card"])
video_path, cam_index = None, 0
if src_kind == "Video file":
    up = st.sidebar.file_uploader("Drone video", type=["mp4", "mov", "avi", "mkv"])
    if up:
        tmp = Path(tempfile.gettempdir()) / f"rescue_{up.name}"
        tmp.write_bytes(up.getbuffer())
        video_path = str(tmp)
elif src_kind == "Webcam / capture card":
    cam_index = st.sidebar.number_input("Camera number", 0, 9, 0)

default_models = ["thermal"] if "thermal" in src_kind else ["people", "body"]
use = st.sidebar.multiselect("Detection models", ["people", "body", "thermal"], default=default_models,
                             help="people = seen from above | body = head/limbs in rubble | thermal = heat camera")
conf = st.sidebar.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05,
                         help="Rescue default 0.25: a false alarm is better than a missed person")
alt = st.sidebar.slider("Drone height (m)", 5, 60, 15)
hazard = st.sidebar.selectbox("Danger in this area", list(rc.HAZARDS))
minutes = st.sidebar.slider("Minutes since disaster", 0, 240, 30)
every = st.sidebar.slider("Check every N frames", 1, 10, 2, help="Higher = smoother video, fewer checks")
run = st.sidebar.toggle("▶ Start scanning")
if st.sidebar.button("Clear alerts"):
    st.session_state.pop("book", None)
st.sidebar.caption("GPS is simulated (search path near IIT Bombay) until ArduPilot telemetry is connected.")

# ---------------- layout ----------------
st.title("Search & Rescue Scan")
col_vid, col_list = st.columns([3, 2])
video_ph = col_vid.empty()
stats_ph = col_vid.empty()
col_list.subheader("Rescue priority")
list_ph = col_list.empty()
map_col, snap_col = st.columns([3, 2])
map_col.subheader("Map")
map_ph = map_col.empty()
snap_col.subheader("Top alerts (confirm before sending rescuers)")
snap_ph = snap_col.empty()

book: rc.AlertBook = st.session_state.setdefault("book", rc.AlertBook())
drone: rc.SimDrone = st.session_state.setdefault("drone", rc.SimDrone())
drone.alt_m = alt


def shrink(img):
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img


def frames():
    """Yield BGR frames from the chosen source. Sample photos play once."""
    if src_kind in SAMPLES:
        files = sorted(SAMPLES[src_kind].glob("*.jpg"))
        if not files:
            st.error(f"No .jpg photos in {SAMPLES[src_kind]}")
            return
        for f in files:
            img = shrink(cv2.imread(str(f)))
            for _ in range(6):  # hold each photo so alerts confirm (3+ sightings)
                yield img
                time.sleep(0.1)
        return
    if src_kind == "Video file" and not video_path:
        st.warning("Upload a video file first.")
        return
    cap = cv2.VideoCapture(video_path if src_kind == "Video file" else int(cam_index))
    if not cap.isOpened():
        st.error("Could not open the video source.")
        return
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield shrink(f)
    cap.release()


def draw(frame, dets):
    out = frame.copy()
    for name, det in dets.items():
        if len(det) == 0:
            continue
        labels = [f"{l} {c:.2f}" for l, c in zip(det.data["label"], det.confidence)]
        out = sv.BoxAnnotator(color=BOX[name], thickness=2).annotate(out, det)
        out = sv.LabelAnnotator(color=BOX[name], text_scale=0.45, text_padding=2).annotate(out, det, labels)
    return out


def render_side():
    alerts = book.confirmed()
    if alerts:
        df = pd.DataFrame([{"#": i + 1, "Level": a.level, "What": a.label, "Model": a.source,
                            "Score": a.score, "Conf": round(a.conf, 2),
                            "Lat": round(a.lat, 6), "Lon": round(a.lon, 6)} for i, a in enumerate(alerts)])
        list_ph.dataframe(df.style.map(lambda v: f"background-color:{COLORS.get(v, '')}", subset=["Level"]),
                          hide_index=True, width="stretch", height=330)
    else:
        list_ph.info("No confirmed alerts yet (needs 3+ sightings).")
    lat, lon = drone.position()
    pts = [{"lat": a.lat, "lon": a.lon, "color": COLORS[a.level], "size": 4} for a in alerts]
    pts.append({"lat": lat, "lon": lon, "color": "#3b82f6", "size": 8})
    map_ph.map(pd.DataFrame(pts), latitude="lat", longitude="lon", color="color", size="size", zoom=17)
    with snap_ph.container():
        cols = st.columns(3)
        for c, a in zip(cols, alerts[:3]):
            if a.snapshot is not None and a.snapshot.size:
                c.image(cv2.cvtColor(a.snapshot, cv2.COLOR_BGR2RGB),
                        caption=f"{a.level} · {a.label} · {a.score}", width="stretch")


render_side()

if run:
    if not use:
        st.warning("Pick at least one detection model.")
        st.stop()
    models = {n: get_model(n) for n in use}
    hazard_pts = rc.HAZARDS[hazard]
    last_dets, n, t0, last_side = {}, 0, time.time(), 0.0
    for frame in frames():
        n += 1
        if n % every == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pos = drone.position()
            last_dets = {}
            for name, m in models.items():
                det = rc.detect(m, name, rgb, conf)
                last_dets[name] = book.update(name, det, frame, pos, alt, hazard_pts, minutes)
        video_ph.image(cv2.cvtColor(draw(frame, last_dets), cv2.COLOR_BGR2RGB), width="stretch")
        fps = n / max(time.time() - t0, 1e-6)
        found = sum(len(d) for d in last_dets.values())
        stats_ph.caption(f"{fps:.1f} FPS · {found} in view · {len(book.confirmed())} confirmed alerts · "
                         f"drone {alt} m · danger: {hazard}")
        if time.time() - last_side > 1.0:
            render_side()
            last_side = time.time()
    render_side()
    if n:
        st.success(f"Scan finished: {n} frames, {len(book.confirmed())} confirmed alerts. "
                   "Switch 'Start scanning' off and on to scan again.")
