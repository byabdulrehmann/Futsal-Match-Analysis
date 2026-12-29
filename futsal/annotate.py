"""Click the pitch points in one frame of each video. Left click places a point, S skips it, U undoes."""
import json
from pathlib import Path

import cv2

from .camera import Camera
from .match import filmed
from .pitch import KEYPOINTS


def points(frame, title):
    names, done = list(KEYPOINTS), []
    scale = min(1, 1600 / frame.shape[1])
    small = cv2.resize(frame, None, fx=scale, fy=scale)

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(done) < len(names):
            done.append((x / scale, y / scale))
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    while len(done) < len(names):
        view = small.copy()
        cv2.putText(view, f"Click: {names[len(done)]}   (S skip, U undo, Esc stop)", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        for p in filter(None, done):
            cv2.circle(view, (int(p[0] * scale), int(p[1] * scale)), 5, (60, 206, 166), -1, cv2.LINE_AA)
        cv2.imshow(title, view)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("s"):
            done.append(None)
        elif key == ord("u") and done:
            done.pop()
        elif key == 27:
            break
    cv2.destroyWindow(title)
    return {n: list(p) for n, p in zip(names, done) if p}


def run(folder):
    folder, out = Path(folder), {}
    for side in filmed(folder):
        capture = cv2.VideoCapture(str(folder / f"{side}.mp4"))
        ok, frame = capture.read()
        capture.release()
        if not ok:
            raise FileNotFoundError(f"cannot read {folder / f'{side}.mp4'}")
        size = [frame.shape[1], frame.shape[0]]
        out[side] = {"size": size, "points": points(frame, f"{side} camera")}
        print(f"{side}: {Camera.from_points(out[side]['points'], size).error:.1f} pixels average error")
    (folder / "calibration.json").write_text(json.dumps(out, indent=1), encoding="utf8")
