"""Offline rescue-drone detection on the ground-station laptop.

Examples:
  python detect.py --model body    --source photo.jpg
  python detect.py --model thermal --source flight.mp4 --save
  python detect.py --model people  --source 0          # webcam
"""
import argparse
import time
from pathlib import Path

import cv2
import supervision as sv
import torch
from rfdetr import RFDETRSmall

HERE = Path(__file__).parent
MODELS = {
    "body": HERE / "models" / "body_parts.pt",
    "thermal": HERE / "models" / "thermal.pt",
    "people": HERE / "models" / "people.pt",
}


def read_checkpoint_info(path):
    """Class names and input size saved by Roboflow training, if present."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = ckpt.get("args") if isinstance(ckpt, dict) else None
    get = (lambda k: getattr(args, k, None)) if args is not None and not isinstance(args, dict) else (
        lambda k: (args or {}).get(k))
    return get("class_names"), get("resolution")


def load_model(name):
    path = MODELS.get(name, Path(name))
    if not path.exists():
        raise SystemExit(f"Model file not found: {path}")
    class_names, resolution = read_checkpoint_info(path)
    kwargs = {"pretrain_weights": str(path)}
    if resolution:
        kwargs["resolution"] = int(resolution)
    if class_names:
        kwargs["num_classes"] = len(class_names)
    model = RFDETRSmall(**kwargs)
    return model, list(class_names or [])


def label_for(class_names, class_id, conf):
    name = class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id)
    return f"{name} {conf:.2f}"


def run(model, class_names, source, conf, save, show):
    box = sv.BoxAnnotator(thickness=2)
    text = sv.LabelAnnotator(text_scale=0.5, text_padding=3)

    def annotate(frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        det = model.predict(rgb, threshold=conf).with_nms(threshold=0.5, class_agnostic=True)
        labels = [label_for(class_names, int(c), float(s)) for c, s in zip(det.class_id, det.confidence)]
        out = box.annotate(frame_bgr.copy(), det)
        return text.annotate(out, det, labels), det

    src = Path(str(source))
    if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(src))
        if frame is None:
            raise SystemExit(f"Could not read image: {src}")
        out, det = annotate(frame)
        print(f"{len(det)} detections")
        for c, s in zip(det.class_id, det.confidence):
            print("  ", label_for(class_names, int(c), float(s)))
        if save:
            dst = src.with_name(src.stem + "_detected" + src.suffix)
            cv2.imwrite(str(dst), out)
            print("saved", dst)
        if show:
            cv2.imshow("rescue-drone", out)
            cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video/camera: {source}")
    writer = None
    frames, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out, det = annotate(frame)
        frames += 1
        fps = frames / (time.time() - t0)
        cv2.putText(out, f"{len(det)} found | {fps:.1f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        if save:
            if writer is None:
                dst = Path(str(source)).with_suffix("").as_posix() + "_detected.mp4" if not str(source).isdigit() else "camera_detected.mp4"
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 15, (w, h))
                print("saving to", dst)
            writer.write(out)
        if show:
            cv2.imshow("rescue-drone (q to quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"{frames} frames, {frames / max(time.time() - t0, 1e-6):.1f} FPS average")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="people", help="body | thermal | people | path to a .pt file")
    p.add_argument("--source", required=True, help="image, video file, or camera number (0)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (rescue default 0.25)")
    p.add_argument("--save", action="store_true", help="save annotated output")
    p.add_argument("--no-show", action="store_true", help="don't open a window")
    a = p.parse_args()
    model, names = load_model(a.model)
    print("classes:", names or "(not stored in checkpoint)", "| GPU:", torch.cuda.is_available())
    run(model, names, a.source, a.conf, a.save, not a.no_show)


if __name__ == "__main__":
    main()
