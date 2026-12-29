"""Test the ball tracking on a real match: the ISSIA football dataset, cameras 3 and 4, against hand-marked positions.

The footage is not in this repository. It is for non-commercial research only:
https://pspagnolo.jimdofree.com/download (videos and annotations)
https://github.com/mguti97/SoccerNet-v3D/releases (issia_calibration.json, ISSIA-3D.csv, yolo-sn-ball.pt)

Rename the "ID-3" and "ID-4" videos to cam3.avi and cam4.avi. Put them,
issia_calibration.json, ISSIA-3D.csv and the YOLO weights in one folder, then:
  python benchmarks/issia.py FOLDER detect 1029 1089
  python benchmarks/issia.py FOLDER score 1029 1089
  python benchmarks/issia.py FOLDER draw 1949 2133
Frame numbers are those of ISSIA-3D.csv.
"""
import ast
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futsal import pitch

pitch.LENGTH, pitch.WIDTH = 105.0, 68.0  # a football pitch; set before the other modules read it
from futsal import ball, detect, players, review
from futsal.camera import Camera, triangulate

FPS, CAMERAS = 25, (3, 4)
WEIGHTS = ("yolo-sn-ball.pt", "yolo11m.pt", "yolov8m.pt")
FLIP = np.diag([1.0, -1.0, -1.0])  # their z points down and y the other way


def cameras(folder):
    data = json.loads((folder / "issia_calibration.json").read_text())
    out = []
    for c in (data[f"cam{i}"] for i in CAMERAS):
        K = [[c["x_focal_length"], 0, c["principal_point"][0]], [0, c["y_focal_length"], c["principal_point"][1]], [0, 0, 1]]
        R = np.array(c["rotation_matrix"]) @ FLIP
        centre = FLIP @ c["position_meters"] + (pitch.LENGTH / 2, pitch.WIDTH / 2, 0)
        out.append(Camera(K, R, -R @ centre, (1920, 1080)))
    return out


def truth(folder, start, end):
    """Hand-marked ball: pixels in each camera, and 3D where both cameras have it."""
    n = end - start
    pixels, where = np.full((2, n, 2), np.nan), np.full((n, 3), np.nan)
    for row in csv.DictReader(open(folder / "ISSIA-3D.csv")):
        t = int(row["frame"]) - start
        if not 0 <= t < n:
            continue
        for k, i in enumerate(CAMERAS):
            if row[f"x_cam{i}"]:
                pixels[k, t] = float(row[f"x_cam{i}"]), float(row[f"y_cam{i}"])
        if ast.literal_eval(row["cam_list"] or "[]") == list(CAMERAS):
            where[t] = FLIP @ ast.literal_eval(row["ball_3D"]) + (pitch.LENGTH / 2, pitch.WIDTH / 2, 0)
    return pixels, where


def saved(folder, camera):
    """Detections so far, by frame. One line a frame, so a stopped run can carry on."""
    path = folder / f"cam{camera}.jsonl"
    return {r["t"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def run_models(folder, start, end):
    from ultralytics import YOLO
    models = {w: YOLO(str(folder / w)) for w in WEIGHTS}
    for i in CAMERAS:
        done = saved(folder, i)
        capture = cv2.VideoCapture(str(folder / f"cam{i}.avi"))
        for _ in range(start):
            capture.grab()
        with open(folder / f"cam{i}.jsonl", "a") as out:
            for t in range(start, end):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"camera {i} ended at frame {t}")
                if t not in done:
                    out.write(json.dumps({"t": t, **detect.analyse_frame(frame, models, models["yolo11m.pt"])}) + "\n")
                    out.flush()


def score(folder, start, end):
    cams = cameras(folder)
    pixels, where = truth(folder, start, end)
    views = [[done[t] for t in range(start, end)] for done in (saved(folder, i) for i in CAMERAS)]
    marked = ~np.isnan(pixels[:, :, 0])
    print(f"Frames {start} to {end}: ball marked in {marked[0].sum()} (camera 3), {marked[1].sum()} (camera 4), {(~np.isnan(where[:, 0])).sum()} in 3D")
    for name in WEIGHTS:
        hits = [np.mean([any(d[3] == name and np.hypot(d[0] - p[0], d[1] - p[1]) < 15 for d in f["ball"])
                         for f, p, m in zip(v, q, k) if m]) for v, q, k in zip(views, pixels, marked)]
        print(f"  {name:18} sees the ball in {hits[0]:.0%} and {hits[1]:.0%} of them")
    balls = [[f["ball"] for f in v] for v in views]
    known = ~np.isnan(where[:, 0])
    gap = [np.median(triangulate(*c, *pixels[:, known])[1]) for c in (cams, ball.line_up(cams, balls))]
    print(f"  the cameras miss each other at the marked ball by {gap[0]:.1f} px as published, {gap[1]:.1f} px after line_up")
    position, speed, source = ball.track(cams, balls, FPS)
    found = known & ~np.isnan(position[:, 0])
    error = np.linalg.norm(position[found] - where[found], axis=1)
    near = (error < 1).sum()
    print(f"  tracked: a position in {found.sum()} of {known.sum()} ({found.sum() / known.sum():.0%}), within 1 m in {near} ({near / known.sum():.0%})")
    if len(error):
        print(f"  error: median {np.median(error):.2f} m, 95% {np.percentile(error, 95):.2f} m; height median {np.median(np.abs(position[found, 2] - where[found, 2])):.2f} m")
        print(f"  found by: { {k: int((source[found] == k).sum()) for k in ('two cameras', 'one camera', 'filled')} }")
    people = players.track(cams, [[f["players"] for f in v] for v in views], FPS)
    count = lambda v: np.median([len(f["players"]) for f in v])
    print(f"  people: typically {count(views[0]):.0f} and {count(views[1]):.0f} seen a frame, {len(people)} tracks in {(end - start) / FPS:.0f} s: {sum(p['team'] == 'A' for p in people)} light, {sum(p['team'] == 'B' for p in people)} dark, {sum(p['team'] is None for p in people)} other")
    return position, where, source, people


def football_lines():
    """Markings of the 105 by 68 m pitch. pitch.lines() has the futsal ones."""
    L, W = pitch.LENGTH, pitch.WIDTH
    arc = lambda x, a, b: [(x + 9.15 * np.cos(t), W / 2 + 9.15 * np.sin(t), 0) for t in np.radians(np.linspace(a, b, 60))]
    out = [[(0, 0, 0), (L, 0, 0), (L, W, 0), (0, W, 0), (0, 0, 0)], [(L / 2, 0, 0), (L / 2, W, 0)], arc(L / 2, 0, 360)]
    for end, way in ((0, 1), (L, -1)):
        for deep, half in ((16.5, 20.16), (5.5, 9.16)):
            x = end + way * deep
            out.append([(end, W / 2 - half, 0), (x, W / 2 - half, 0), (x, W / 2 + half, 0), (end, W / 2 + half, 0)])
        out.append([(end, W / 2 - 3.66, 0), (end, W / 2 - 3.66, 2.44), (end, W / 2 + 3.66, 2.44), (end, W / 2 + 3.66, 0)])
        out.append(arc(end + way * 11, *((-53, 53) if way == 1 else (127, 233))))
    return [np.array(k, float) for k in out]


def draw(folder, start, end):
    """Pictures of the results for the README. No video frames: the footage may not be published."""
    position, where, _, people = score(folder, start, end)
    t = end - start - 1  # the last frame, with the whole ball path behind it
    docs, big = Path(__file__).resolve().parents[1] / "docs", 2
    canvas = lambda w, h: np.full((h * big, w * big, 3), review.INK, np.uint8)
    line = lambda image, points, colour, width: cv2.polylines(image, [np.int32(np.round(points))], False, colour, width * big, cv2.LINE_AA)
    here = [p for p in people if not np.isnan(p["position"][t]).any()]
    orange, grey = (60, 180, 255), (92, 84, 86)
    path, marked = position[~np.isnan(position[:, 0])], where[~np.isnan(where[:, 0])]

    image = canvas(1280, 840)
    pixel = lambda q: np.array([64 + q[..., 0] * 10.97, 794 - q[..., 1] * 10.97]).T * big
    for k in football_lines():
        line(image, pixel(k), grey, 1)
    for q in pixel(marked):
        cv2.circle(image, tuple(map(int, q)), 5 * big, review.COLOURS["A"], big, cv2.LINE_AA)
    line(image, pixel(path), orange, 2)
    for p in here:
        cv2.circle(image, tuple(map(int, pixel(p["position"][t]))), 9 * big, review.COLOURS[p["team"]], -1, cv2.LINE_AA)
    cv2.circle(image, tuple(map(int, pixel(position[t]))), 6 * big, orange, -1, cv2.LINE_AA)
    cv2.imwrite(str(docs / "real-match.png"), image)

    views = []
    for camera in cameras(folder):
        image, scale = canvas(640, 360), 640 * big / camera.size[0]
        for k in football_lines():
            k = np.concatenate([np.linspace(a, b, 40) for a, b in zip(k, k[1:])])
            depth = (k @ camera.R.T + camera.t)[:, 2]
            for piece in np.split(np.arange(len(k)), np.flatnonzero(np.diff(depth > 1)) + 1):
                if depth[piece[0]] > 1:
                    line(image, np.clip(camera.project(k[piece]) * scale, -20000, 20000), grey, 1)
        for p in here:
            foot, head = camera.project([(*p["position"][t], 0), (*p["position"][t], 1.8)]) * scale
            line(image, [foot, head], review.COLOURS[p["team"]], 5)
        line(image, camera.project(path) * scale, orange, 2)
        cv2.circle(image, tuple(map(int, camera.project(position[t:t + 1])[0] * scale)), 5 * big, orange, -1, cv2.LINE_AA)
        views.append(image)
    cv2.imwrite(str(docs / "real-cameras.png"), np.hstack([views[0], np.full((360 * big, 8, 3), 70, np.uint8), views[1]]))


if __name__ == "__main__":
    folder, command, start, end = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    {"detect": run_models, "score": score, "draw": draw}[command](folder, start, end)
