"""GazeTrail: draw eye-movement trace lines onto a video."""
import argparse, csv, sys, urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL = Path(__file__).with_name("face_landmarker.task")
# iris centre, eye corner A, eye corner B
EYES = {"right": (468, 33, 133), "left": (473, 362, 263)}
COLORS = {"right": (0, 255, 0), "left": (0, 200, 255)}  # BGR

def to_eye_coords(iris, a, b):
    """Iris position relative to the eye, so head movement is cancelled."""
    axis = b - a
    width = np.linalg.norm(axis)
    if width < 1:
        return None
    x = axis / width
    y = np.array([-x[1], x[0]])
    d = iris - (a + b) / 2
    return np.array([d @ x, d @ y]) / width

def to_frame_coords(rel, a, b, gain):
    axis = b - a
    perp = np.array([-axis[1], axis[0]])
    return (a + b) / 2 + gain * (rel[0] * axis + rel[1] * perp)

def draw_trail(frame, points, color):
    for i in range(1, len(points)):
        p, q = points[i - 1], points[i]
        if p is None or q is None:
            continue
        thick = 1 + int(2 * i / len(points))
        cv2.line(frame, tuple(map(int, p)), tuple(map(int, q)), color, thick, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("-o", "--output", default="output.mp4")
    ap.add_argument("--trail", type=int, default=45, help="trail length in frames")
    ap.add_argument("--gain", type=float, default=3.0, help="magnify movement (1 = true size)")
    ap.add_argument("--csv", help="also save iris positions")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        sys.exit(f"Cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = (int(cap.get(3)), int(cap.get(4)))
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not out.isOpened():
        sys.exit(f"Cannot write {args.output}")

    if not MODEL.exists():
        print("Downloading face model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1)

    history = {name: deque(maxlen=args.trail) for name in EYES}
    rows, n = [], 0
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(image, int(n * 1000 / fps))
            if not res.face_landmarks:
                for h in history.values():
                    h.append(None)
            else:
                lm = res.face_landmarks[0]
                pt = lambda i: np.array([lm[i].x * size[0], lm[i].y * size[1]])
                for name, (i, a, b) in EYES.items():
                    rel = to_eye_coords(pt(i), pt(a), pt(b))
                    history[name].append(rel)
                    if rel is None:
                        continue
                    points = [None if r is None else to_frame_coords(r, pt(a), pt(b), args.gain)
                              for r in history[name]]
                    draw_trail(frame, points, COLORS[name])
                    cv2.circle(frame, tuple(map(int, points[-1])), 3, COLORS[name], -1)
                    rows.append([n, name, *pt(i).round(2), *rel.round(4)])
            out.write(frame)
            n += 1
    cap.release()
    out.release()
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "eye", "iris_x", "iris_y", "rel_x", "rel_y"])
            w.writerows(rows)
    print(f"Done: {n} frames -> {args.output}")

if __name__ == "__main__":
    main()
