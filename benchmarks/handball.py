"""Test the one-camera mode on a real match: a handball clip from TeamTrack, against hand-checked player boxes.

A handball court is 40 by 20 m with 3 by 2 m goals, like futsal. The videos and labels are at
https://www.kaggle.com/datasets/atomscott/teamtrack (teamtrack-mot/handball_side). For each clip save
img1.mp4 as NAME.mp4 and gt/gt.txt as NAME_gt.txt in one folder, with the YOLO weights. For the court
positions, get train/1st_fisheye_60-90 as "dev", and teamtrack-trajectory/Handball/train/1st_fisheye_60-90_0.txt
as dev_court.txt. The camera does not move between clips. Then:
  python benchmarks/handball.py FOLDER detect NAME
  python benchmarks/handball.py FOLDER score NAME
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futsal.pitch import lines
from futsal import ball, detect, players, review
from futsal.camera import Camera

SIZE, FPS, STEP = (3300, 450), 10, 3  # every third frame of a 30 fps video
WEIGHTS = ("yolo11m.pt",)  # yolov8m.pt and the football ball model were tried too: none of them sees this 8 pixel ball
# Clicked on the floor: the 28 by 15 m basketball court painted in the middle of the hall
FLOOR = {(6, 2.5): (759.6, 212.7), (34, 2.5): (1982.7, 227.7), (20, 2.5): (1308.8, 225.0), (6, 17.5): (1141.4, 58.1),
         (34, 17.5): (1506.3, 53.9), (20, 17.5): (1314.3, 54.6), (20, 8.2): (1312.0, 110.0), (20, 11.8): (1312.9, 81.6)}
# Foot and top of each goal post, 2 m apart
POSTS = [((892.3, 108.1), (865.4, 69.2)), ((973.8, 81.5), (951.9, 52.7)), ((1803.8, 99.6), (1830.8, 54.6)), ((1699.2, 76.2), (1717.3, 41.2))]


def camera():
    """The video is cropped from a wide lens, so the optical centre is not in the middle and has to be fitted too."""
    world, pixels = np.array(list(FLOOR), float), np.array(list(FLOOR.values()))
    back, _ = cv2.findHomography(pixels, world)
    feet = cv2.perspectiveTransform(np.array([[p[0] for p in POSTS]]), back)[0]
    points = np.vstack([np.c_[world, np.zeros(len(world))], np.c_[feet, np.zeros(4)], np.c_[feet, np.full(4, 2.0)]])
    seen = np.vstack([pixels, *np.transpose(POSTS, (1, 0, 2))])

    def build(v):
        K = [[v[0], 0, v[2]], [0, v[1], v[3]], [0, 0, 1]]
        turn = cv2.Rodrigues(v[4:7])[0]
        return Camera(K, turn, -turn @ v[7:10], SIZE)
    best = None
    for focal in (500, 900, 1500):
        start = Camera.look_at((20, -6, 6), (20, 10, 0), focal, SIZE)
        first = np.r_[focal, focal, SIZE[0] / 2.5, 0, cv2.Rodrigues(start.R)[0].ravel(), start.centre]
        fit = least_squares(lambda v: np.nan_to_num(build(v).project(points) - seen, nan=1e4).ravel(), first, x_scale=np.r_[[500] * 4, [0.3] * 3, [5] * 3], loss="soft_l1", max_nfev=2000)
        if best is None or fit.cost < best.cost:
            best = fit
    out = build(best.x)
    out.error = float(np.median(np.linalg.norm(out.project(points) - seen, axis=1)))
    return out


def saved(folder, name):
    path = folder / f"{name}.jsonl"
    return {r["t"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def in_halves(frame, *models):
    """YOLO shrinks a very wide frame until the players vanish, so look at each half and keep what is centred in it."""
    middle, spare, out = frame.shape[1] // 2, 150, {"ball": [], "players": []}
    for start, end in ((0, middle), (middle, frame.shape[1])):
        left = max(0, start - spare)
        found = detect.analyse_frame(frame[:, left:end + spare], *models, size=1664)
        out["ball"] += [(b[0] + left, *b[1:]) for b in found["ball"] if start <= b[0] + left < end]
        out["players"] += [[b[0] + left, b[1], b[2] + left, *b[3:]] for b in found["players"] if start <= (b[0] + b[2]) / 2 + left < end]
    return out


def run_models(folder, name, limit=None):
    """One line a frame, so a stopped run can carry on."""
    from ultralytics import YOLO
    models = {w: YOLO(str(folder / w)) for w in WEIGHTS}
    done, capture, t = saved(folder, name), cv2.VideoCapture(str(folder / f"{name}.mp4")), 0
    with open(folder / f"{name}.jsonl", "a") as out:
        while capture.grab() and (limit is None or t < int(limit)):
            if t % STEP == 0 and t not in done:
                frame = capture.retrieve()[1]
                out.write(json.dumps({"t": t, **in_halves(frame, models, models["yolo11m.pt"])}) + "\n")
                out.flush()
            t += 1


def labels(folder, name):
    """{frame: {id: (x, y, w, h)}} and the id of the ball, which is by far the smallest box."""
    boxes = {}
    for t, i, *box in np.loadtxt(folder / f"{name}_gt.txt", delimiter=",")[:, :6]:
        boxes.setdefault(int(t) - 1, {})[int(i)] = box
    area = {}
    for frame in boxes.values():
        for i, b in frame.items():
            area.setdefault(i, []).append(b[2] * b[3])
    return boxes, min(area, key=lambda i: np.median(area[i]))


def feet(boxes):
    return np.array([(b[0] + b[2] / 2, b[1] + b[3]) for b in boxes])


def court(folder):
    """The dataset's own pixels to metres, recovered from a clip that has both. It does not use our calibration."""
    metres = np.genfromtxt(folder / "dev_court.txt", delimiter=",")
    boxes, the_ball = labels(folder, "dev")
    n = metres.shape[1] // 2
    pixels = [feet([boxes[t][i] for i in sorted(boxes[t]) if i != the_ball]) for t in range(len(metres))]
    H, _ = cv2.findHomography(np.concatenate(pixels), metres[:, :2 * n].reshape(-1, 2), cv2.RANSAC, 1.0)
    return lambda p: cv2.perspectiveTransform(np.asarray(p, float)[None], H)[0] * [1, -1] + [0, 20]  # their y points at the camera


def score(folder, name):
    cam, seen, to_court = camera(), saved(folder, name), court(folder)
    times = sorted(seen)
    boxes, the_ball = labels(folder, name)
    people = players.track([cam], [[seen[t]["players"] for t in times]], FPS)
    position, _, _ = ball.track([cam], [[seen[t]["ball"] for t in times]], FPS)
    total = hits = close = extra = switches = boxed = 0
    errors, owner, tracks_of = [], {}, {}
    ball_seen, ball_tracked, ball_n = {w: 0 for w in WEIGHTS}, 0, 0
    for k, t in enumerate(times):
        ids = [i for i in boxes[t] if i != the_ball]
        real = to_court(feet([boxes[t][i] for i in ids]))
        here = [p for p in people if not np.isnan(p["position"][k]).any()]
        distance = np.linalg.norm(real[:, None] - np.array([p["position"][k] for p in here]).reshape(1, -1, 2), axis=2)
        rows, cols = linear_sum_assignment(np.minimum(distance, 2.0))
        pairs = [(a, b) for a, b in zip(rows, cols) if distance[a, b] < 2.0]
        total, hits, extra = total + len(ids), hits + len(pairs), extra + len(here) - len(pairs)
        for a, b in pairs:
            i, track = ids[a], here[b]["id"]
            errors.append(distance[a, b])
            switches += owner.get(i, track) != track
            owner[i] = track
        for i in ids:  # did YOLO box this person at all, whatever the tracking made of it
            x, y, w, h = boxes[t][i]
            overlap = [max(0, min(q[2], x + w) - max(q[0], x)) * max(0, min(q[3], y + h) - max(q[1], y)) for q in seen[t]["players"]]
            boxed += any(o / (w * h + (q[2] - q[0]) * (q[3] - q[1]) - o) > 0.4 for o, q in zip(overlap, seen[t]["players"]))
        if the_ball in boxes[t]:
            x, y, w, h = boxes[t][the_ball]
            at, ball_n = np.array([x + w / 2, y + h / 2]), ball_n + 1
            for model in WEIGHTS:
                ball_seen[model] += any(b[3] == model and np.hypot(*(at - b[:2])) < 15 for b in seen[t]["ball"])
            ball_tracked += not np.isnan(position[k, 0]) and np.hypot(*(cam.project([position[k]])[0] - at)) < 30
    print(f"{name}: {len(times)} frames, {len(times) / FPS:.0f} s, calibration fits the painted lines to {cam.error:.1f} px")
    print(f"  YOLO boxes {boxed / total:.0%} of the labelled players")
    print(f"  tracking places {hits / total:.0%} of them within 2 m and {np.sum(np.array(errors) < 1) / total:.0%} within 1 m; typical error {np.median(errors):.2f} m, 95% {np.percentile(errors, 95):.2f} m")
    print(f"  {extra / len(times):.1f} tracked people a frame match no labelled player; {len(people)} tracks; {switches} identity switches")
    print("  ball: " + ", ".join(f"{m} sees it in {v / ball_n:.0%}" for m, v in ball_seen.items()) + f"; the tracked ball is within 30 px in {ball_tracked / ball_n:.0%}")
    return cam, people, position, times


def draw(folder, name):
    """Real frames 5, 15 and 25 s in, with the tracks on them, and a map of the middle one. Fixed times, not the best ones."""
    cam, people, _, times = score(folder, name)
    boxes, the_ball = labels(folder, name)
    video, width, rows = cv2.VideoCapture(str(folder / f"{name}.mp4")), 2400, []
    left, right, bottom = 800, 2000, 230  # where nearly all the play is; the full frame is too wide to see anyone
    zoom = width / (right - left)
    for second in (5, 15, 25):
        k = min(second * FPS, len(times) - 1)
        video.set(cv2.CAP_PROP_POS_FRAMES, times[k])
        frame = cv2.resize(video.read()[1][:bottom, left:right], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        for p in people:
            if not np.isnan(p["position"][k]).any():
                x, y = cam.project([(*p["position"][k], 0)])[0] * zoom - [left * zoom, 0]
                cv2.ellipse(frame, (int(x), int(y)), (26, 9), 0, 0, 360, (60, 180, 255), 3, cv2.LINE_AA)
        rows += [frame, np.full((10, width, 3), review.INK, np.uint8)]
    k = min(15 * FPS, len(times) - 1)
    image, scale = np.full((1180, width, 3), review.INK, np.uint8), 54
    pixel = lambda q: tuple(int(v) for v in (120 + q[0] * scale, 1130 - q[1] * scale))
    for l in lines():
        cv2.polylines(image, [np.array([pixel(q) for q in l])], False, (92, 84, 86), 2, cv2.LINE_AA)
    for q in court(folder)(feet([b for i, b in boxes[times[k]].items() if i != the_ball])):
        cv2.circle(image, pixel(q), 22, review.COLOURS["A"], 2, cv2.LINE_AA)
    for p in people:
        if not np.isnan(p["position"][k]).any():
            cv2.circle(image, pixel(p["position"][k]), 11, (60, 180, 255), -1, cv2.LINE_AA)
    cv2.imwrite(str(Path(__file__).resolve().parents[1] / "docs" / "real-handball.jpg"), np.vstack(rows + [image]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    {"detect": run_models, "score": score, "draw": draw}[sys.argv[2]](Path(sys.argv[1]), *sys.argv[3:])
