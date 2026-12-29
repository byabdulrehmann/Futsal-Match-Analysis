"""Run the YOLO models over both videos and save what they saw. Needs requirements-video.txt."""
import json
from pathlib import Path

import cv2
import numpy as np

from .match import filmed

BALL_CONFIDENCE = 0.08  # low on purpose: voting and the path search remove the wrong ones
PLAYER_CONFIDENCE = 0.35
NUMBER_CONFIDENCE = 0.6


def look(model, frame, size):
    """[(x1, y1, x2, y2, confidence, class name)] for everything the model sees."""
    result = model.predict(frame, conf=min(BALL_CONFIDENCE, PLAYER_CONFIDENCE), imgsz=size, verbose=False)[0]
    found = result.boxes
    return [(*map(float, xyxy), float(c), result.names[int(k)]) for xyxy, c, k in zip(found.xyxy.tolist(), found.conf.tolist(), found.cls.tolist())]


def analyse_frame(frame, ball_models, player_model, number_model=None, size=1920):
    seen = {}  # a model used for both jobs runs once
    for model in [*ball_models.values(), player_model]:
        if id(model) not in seen:
            seen[id(model)] = look(model, frame, size)
    ball = [((x1 + x2) / 2, (y1 + y2) / 2, c, name) for name, model in ball_models.items()
            for x1, y1, x2, y2, c, kind in seen[id(model)] if "ball" in kind and c >= BALL_CONFIDENCE]
    people = [b for b in seen[id(player_model)] if ("person" in b[5] or "player" in b[5]) and b[4] >= PLAYER_CONFIDENCE]
    return {"ball": ball, "players": [[*b[:5], shirt(frame, b), number(number_model, frame, b)] for b in people]}


def shirt(frame, box):
    """Typical colour of the upper body, as RGB."""
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
    part = frame[max(0, int(y1 + 0.2 * h)):int(y1 + 0.5 * h), max(0, int(x1 + 0.25 * w)):int(x2 - 0.25 * w)]
    return np.median(part.reshape(-1, 3), axis=0)[::-1].tolist() if part.size else [128, 128, 128]


def number(model, frame, box):
    """Shirt number from an optional YOLO classifier whose class names are numbers."""
    x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
    if model is None or y2 - y1 < 80:  # too small to read
        return None
    probs = model.predict(frame[y1:y2, x1:x2], verbose=False)[0]
    name = probs.names[int(probs.probs.top1)]
    return name if name.isdigit() and float(probs.probs.top1conf) >= NUMBER_CONFIDENCE else None


def video(path, ball_models, player_model, number_model=None, skip=0, size=1920):
    """`skip` drops frames from the start so both cameras begin at the same moment."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps, t, out = capture.get(cv2.CAP_PROP_FPS), 0, []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        t += 1
        if t <= skip:
            continue
        out.append(analyse_frame(frame, ball_models, player_model, number_model, size))
    capture.release()
    return fps, out


def run(folder):
    from ultralytics import YOLO
    folder = Path(folder)
    settings = json.loads((folder / "match.config.json").read_text(encoding="utf8"))
    models = {name: YOLO(name) for name in settings["ball models"]}
    player_model = models.get(settings["player model"]) or YOLO(settings["player model"])
    number_model = YOLO(settings["number model"]) if settings.get("number model") else None
    out = {}
    for side in filmed(folder):
        rate, out[side] = video(folder / f"{side}.mp4", models, player_model, number_model, settings.get("skip", {}).get(side, 0), settings.get("image size", 1920))
        if out.setdefault("fps", rate) != rate:
            raise ValueError(f"the cameras must share a frame rate, got {out['fps']} and {rate}")
    (folder / "detections.json").write_text(json.dumps(out), encoding="utf8")
