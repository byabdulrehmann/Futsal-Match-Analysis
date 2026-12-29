"""Review video: each camera with the tracks drawn on it, above a map of the pitch."""
from pathlib import Path

import cv2
import numpy as np

from .match import filmed
from .pitch import LENGTH, WIDTH, lines

COLOURS = {"A": (238, 244, 248), "B": (58, 206, 166), None: (150, 150, 150)}  # BGR
INK = (14, 11, 12)


def text(image, words, at, colour=(238, 244, 248), size=0.5):
    cv2.putText(image, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def camera_view(frame, camera, match, t, width=640):
    height = round(width * camera.size[1] / camera.size[0])
    frame = cv2.resize(frame, (width, height))
    scale = width / camera.size[0]
    for p in match["players"]:
        if np.isnan(p["position"][t]).any():
            continue
        x, y = camera.project([(*p["position"][t], 0)])[0] * scale
        if 0 <= x < width and 0 <= y < height:
            cv2.ellipse(frame, (int(x), int(y)), (13, 5), 0, 0, 360, COLOURS[p["team"]], 2, cv2.LINE_AA)
            text(frame, p["number"] or "", (int(x) + 12, int(y) + 12), COLOURS[p["team"]], 0.4)
    trail = match["ball"]["position"][max(0, t - 12):t + 1]
    trail = camera.project(trail[~np.isnan(trail[:, 0])]) * scale if len(trail) else trail
    if len(trail):
        cv2.polylines(frame, [np.nan_to_num(trail, nan=-99).astype(np.int32)], False, (60, 180, 255), 2, cv2.LINE_AA)
    return frame


def map_view(match, t, size=(1280, 440)):
    image = np.full((size[1], size[0], 3), INK, np.uint8)
    scale = 18.5
    pixel = lambda p: (int(p[0] * scale) + 36, size[1] - 36 - int(p[1] * scale))
    for k in lines():
        cv2.polylines(image, [np.array([pixel(p) for p in k])], False, (92, 84, 86), 1, cv2.LINE_AA)
    for p in match["players"]:
        if not np.isnan(p["position"][t]).any():
            at = pixel(p["position"][t])
            cv2.circle(image, at, 9, COLOURS[p["team"]], -1, cv2.LINE_AA)
            text(image, p["number"] or "", (at[0] - 4, at[1] + 4), INK, 0.4)
    ball = match["ball"]["position"][t]
    if not np.isnan(ball).any():
        cv2.circle(image, pixel(ball), 5, (60, 180, 255), -1, cv2.LINE_AA)
        text(image, f"Ball {match['ball']['speed'][t]:.0f} m/s, height {ball[2]:.1f} m", (830, 60))
    now = t / match["fps"]
    text(image, f"{int(now // 60)}:{now % 60:04.1f}", (830, 34), size=0.6)
    names = {p["id"]: f"{p['team']}{p['number'] or '?'}" for p in match["players"]}
    for i, e in enumerate([e for e in match["events"] if e["time"] <= now][-9:]):
        end = f" to {names[e['to']]}" if "to" in e else f", {e['speed']:.0f} m/s" + (", goal" if e["goal"] else "")
        text(image, f"{e['time']:5.1f}  {names[e['player']]} {e['type']}{end}", (830, 100 + 30 * i), COLOURS[e["team"]])
    return image


def write(folder, cameras, match, skip=None):
    folder, skip = Path(folder), skip or {}
    sides = filmed(folder)
    captures = [cv2.VideoCapture(str(folder / f"{side}.mp4")) for side in sides]
    for capture, side in zip(captures, sides):
        for _ in range(skip.get(side, 0)):
            capture.grab()
    out = None
    for t in range(match["frames"]):
        frames = [c.read() for c in captures]
        if not all(ok for ok, _ in frames):
            raise ValueError(f"a video ended early, at frame {t} of {match['frames']}")
        views = [camera_view(f, c, match, t, 1280 // len(sides)) for (_, f), c in zip(frames, cameras)]
        image = np.vstack([np.hstack(views), map_view(match, t)])
        if out is None:
            out = cv2.VideoWriter(str(folder / "review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), match["fps"], image.shape[1::-1])
        out.write(image)
    out.release()
