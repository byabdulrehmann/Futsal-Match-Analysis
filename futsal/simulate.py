"""A made-up match with known answers, seen by two virtual 4K cameras through three imperfect detectors."""
import numpy as np

from .camera import Camera
from .pitch import GOAL_HEIGHT, KEYPOINTS, LENGTH, POST_HIGH, POST_LOW, WIDTH, lines

SIZE = (3840, 2160)
SHIRTS = {"A": (225, 225, 215), "B": (150, 200, 50), None: (30, 30, 35)}
RECALL = {"model 1": 0.61, "model 2": 0.52, "model 3": 0.45}  # share of frames in which each detector sees the ball
HOME = [(2, 10), (10, 10), (19, 4), (19, 16), (27, 10)]       # keeper, back, two wings, pivot


def cameras():
    return [Camera.look_at((-9, -9, 8), (18, 10, 0), 2250, SIZE), Camera.look_at((LENGTH + 9, -9, 8), (LENGTH - 18, 10, 0), 2250, SIZE)]


def people(n, fps, rng):
    """Positions of ten players and a referee. Each drifts around a home spot."""
    t = np.arange(n) / fps
    def drift(size):
        return sum(size / k * np.sin(2 * np.pi * t * k / rng.uniform(14, 26) + rng.uniform(0, 7)) for k in (1, 2, 3))
    out = []
    sway = drift(3.0)
    for team in "AB":
        for i, (x, y) in enumerate(HOME):
            size = 0.5 if i == 0 else 2.6
            px = x + drift(size) + (0 if i == 0 else sway * (1 if team == "A" else -1))
            path = np.c_[px, y + drift(size)]
            path = path if team == "A" else np.array([LENGTH, WIDTH]) - path
            out.append({"team": team, "number": str(i + 1 if i else 1), "path": np.clip(path, 0.4, (LENGTH - 0.4, WIDTH - 0.4))})
    out.append({"team": None, "number": None, "path": np.c_[LENGTH / 2 + drift(4.0), np.full(n, 0.3)]})
    return out


def play(players, n, fps, rng):
    """Ball path and the list of true events."""
    ball, events = np.full((n, 3), np.nan), []
    who, t = 1, 0
    while t < n:
        hold = int(rng.uniform(0.7, 1.8) * fps)
        team = players[who]["team"]
        side = 1 if team == "A" else -1
        end = min(t + hold, n)
        ball[t:end] = np.c_[players[who]["path"][t:end] + (0.4 * side, 0), np.full(end - t, 0.1)]
        t = end
        if t >= n - 3 * fps:
            break
        start, goal = ball[t - 1], LENGTH if side == 1 else 0.0
        if abs(goal - start[0]) < 18 and who % 5 and rng.random() < 0.45:
            on = rng.random() < 0.6
            y = rng.uniform(POST_LOW + 0.3, POST_HIGH - 0.3) if on else rng.choice([POST_LOW - 1.0, POST_HIGH + 1.0])
            target = np.array([goal + 0.9 * side, y, rng.uniform(0.2, GOAL_HEIGHT - 0.4)])
            speed, lift = rng.uniform(15, 24), 0
            events.append({"type": "shot", "time": t / fps, "player": who, "goal": bool(on)})
            receiver = None
        else:
            mates = [i for i in range(10) if players[i]["team"] == team and i != who]
            rivals = [i for i in range(10) if players[i]["team"] != team and i % 5]
            receiver = int(rng.choice(rivals if rng.random() < 0.18 else mates))
            speed, lift = rng.uniform(8, 13), rng.random() < 0.25
            target = np.array([*players[receiver]["path"][min(t + fps, n - 1)], 0.1])
        flight = max(int(np.linalg.norm(target - start) / speed * fps), 6)
        if receiver is not None:
            arrive = min(t + flight, n - 1)
            target = np.array([*players[receiver]["path"][arrive] + (0.4 * (1 if players[receiver]["team"] == "A" else -1), 0), 0.1])
            events.append({"type": "pass" if players[receiver]["team"] == team else "turnover", "time": t / fps, "player": who, "to": receiver})
        s = np.arange(1, flight + 1) / flight
        path = start + s[:, None] * (target - start)
        if lift:
            path[:, 2] += 0.5 * 9.81 * (s * (1 - s)) * (flight / fps) ** 2
        m = min(flight, n - t)
        ball[t:t + m] = path[:m]
        t += m
        if receiver is None:
            t += int(1.5 * fps)  # out of play, then the other keeper has it
            receiver = 5 if team == "A" else 0
        who = receiver
    return ball, events


def detect(camera, players, ball, rng):
    """What three ball detectors and a player detector would report from one camera."""
    w, h = camera.size
    inside = lambda p: not np.isnan(p).any() and 0 <= p[0] < w and 0 <= p[1] < h
    spot = camera.project([KEYPOINTS["penalty spot left"]])[0]
    frames, pixels = [], camera.project(np.nan_to_num(ball, nan=1e6))
    for t in range(len(ball)):
        found = []
        hard = rng.random() ** 0.35  # some frames are harder for every model at once
        for model, recall in RECALL.items():
            if not np.isnan(ball[t, 0]) and inside(pixels[t]) and rng.random() < recall * (0.72 + 0.38 * hard):
                found.append([*(pixels[t] + rng.normal(0, 2.5, 2)), rng.uniform(0.12, 0.8), model])
            if rng.random() < 0.10:  # random false alarm
                found.append([rng.uniform(0, w), rng.uniform(h * 0.2, h), rng.uniform(0.1, 0.5), model])
        if rng.random() < 0.6 and inside(spot):  # the penalty spot looks like a ball
            found.append([*(spot + rng.normal(0, 1.5, 2)), rng.uniform(0.3, 0.6), "model 2"])
        boxes = []
        for p in players:
            x, y = p["path"][t]
            foot, head = camera.project([(x, y, 0), (x, y, 1.8)])
            if inside(foot) and inside(head):
                tall = foot[1] - head[1]
                boxes.append((np.linalg.norm(camera.centre - (x, y, 0)), foot[0] - tall * 0.2, head[1], foot[0] + tall * 0.2, foot[1], p))
        boxes.sort(key=lambda b: b[0])
        seen = []
        for i, (_, x1, y1, x2, y2, p) in enumerate(boxes):
            hidden = max([max(0, min(x2, b[3]) - max(x1, b[1])) * max(0, min(y2, b[4]) - max(y1, b[2])) for b in boxes[:i]] or [0])
            if hidden > 0.55 * (x2 - x1) * (y2 - y1) or rng.random() < 0.06:
                continue
            number = None
            if p["number"] and rng.random() < 0.06:  # a shirt number is rarely readable, and sometimes misread
                number = p["number"] if rng.random() < 0.88 else str(rng.integers(1, 10))
            colour = np.clip(np.array(SHIRTS[p["team"]]) + rng.normal(0, 12, 3), 0, 255)
            jitter = rng.normal(0, 4, 4)
            seen.append([x1 + jitter[0], y1 + jitter[1], x2 + jitter[2], y2 + jitter[3], 0.8, colour.tolist(), number])
        frames.append({"ball": found, "players": seen})
    return frames


def match(seconds=60, fps=25, seed=7):
    """Returns (calibration, detections, truth) in the same format as real footage."""
    rng = np.random.default_rng(seed)
    n = seconds * fps
    squad = people(n, fps, rng)
    ball, events = play(squad, n, fps, rng)
    cams = cameras()
    calibration = {}
    for side, camera in zip(("left", "right"), cams):
        pixels = camera.project(list(KEYPOINTS.values())) + rng.normal(0, 2, (len(KEYPOINTS), 2))  # a person clicks a little off
        ok = (pixels > 0).all(1) & (pixels < SIZE).all(1)
        calibration[side] = {"size": list(SIZE), "points": {k: p.tolist() for k, p, o in zip(KEYPOINTS, pixels, ok) if o}}
    detections = {"fps": fps, **{side: detect(c, squad, ball, rng) for side, c in zip(("left", "right"), cams)}}
    return calibration, detections, {"cameras": cams, "ball": ball, "players": squad, "events": events,
                                     "seen": np.array([any(b[3] == "model 1" and np.hypot(*(c.project([p])[0] - b[:2])) < 12 for b in f["ball"])
                                                       for c, f, p in zip([cams[0]] * n, detections["left"], np.nan_to_num(ball, nan=1e6))])}


def score(result, truth):
    """Compare an analysis with the truth."""
    real = truth["ball"]
    ours = result["ball"]["position"]
    playing = ~np.isnan(real[:, 0])
    both = playing & ~np.isnan(ours[:, 0])
    error = np.linalg.norm(real[both] - ours[both], axis=1)
    out = {"one detector": truth["seen"][playing].mean(), "ball found": both.sum() / playing.sum(), "ball median error": float(np.median(error)), "ball 95% error": float(np.percentile(error, 95)),
           "height median error": float(np.median(np.abs(real[both, 2] - ours[both, 2])))}
    owner = {}
    distances, covered = [], 0
    for i, p in enumerate(truth["players"]):
        d = np.array([np.linalg.norm(q["position"] - p["path"], axis=1) for q in result["players"]])
        d = np.where(np.isnan(d), np.inf, d)
        close = d.min(0) < 1
        ids = d.argmin(0)[close]
        covered += close.mean()
        distances += d.min(0)[close].tolist()
        owner[i] = result["players"][np.bincount(ids).argmax()]["id"] if len(ids) else None
    out |= {"players found": covered / len(truth["players"]), "player median error": float(np.median(distances)), "people tracked": len(result["players"])}
    for kind in ("pass", "turnover", "shot"):
        want = [e for e in truth["events"] if e["type"] == kind]
        got = [e for e in result["events"] if e["type"] == kind]
        left, hit = list(got), 0
        for e in want:
            near = [g for g in left if abs(g["time"] - e["time"]) < 0.6 and g["player"] == owner[e["player"]]]
            if near:
                left.remove(near[0])
                hit += 1
        out[kind] = (hit, len(want), len(got))
    out["goals"] = (sum(e.get("goal", False) for e in result["events"]), sum(e.get("goal", False) for e in truth["events"]))
    return out


def video(path, camera, truth, fps, size=(1280, 720)):
    """Draw the made-up match as one camera would film it."""
    import cv2
    scale = size[0] / camera.size[0]
    pixel = lambda p: tuple(int(v) for v in np.nan_to_num(p * scale, nan=-999))
    base = np.full((size[1], size[0], 3), (92, 82, 70), np.uint8)
    for k in lines():
        cv2.polylines(base, [np.array([pixel(p) for p in camera.project(k)])], False, (235, 235, 235), 2, cv2.LINE_AA)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for t in range(len(truth["ball"])):
        frame = base.copy()
        for p in sorted(truth["players"], key=lambda p: -np.linalg.norm(camera.centre[:2] - p["path"][t])):
            x, y = p["path"][t]
            a, b = camera.project([(x, y, 0.1), (x, y, 1.6)])
            width = max(3, int((a[1] - b[1]) * scale * 0.28))
            cv2.line(frame, pixel(a), pixel(b), SHIRTS[p["team"]][::-1], width, cv2.LINE_AA)
        if not np.isnan(truth["ball"][t, 0]):
            cv2.circle(frame, pixel(camera.project([truth["ball"][t]])[0]), 4, (255, 255, 255), -1, cv2.LINE_AA)
        writer.write(frame)
    writer.release()
