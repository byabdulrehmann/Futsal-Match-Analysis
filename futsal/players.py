"""Players: put every camera on one map, follow each person in metres, then assign teams and shirt numbers."""
from collections import Counter
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .ball import smooth
from .pitch import LENGTH, WIDTH

FOOT_PX = 4.0      # how far off the bottom of a player box usually is
MAX_SPEED = 9.0    # m/s
COLOUR = 40.0      # Lab distance that counts as clearly another shirt
LOST = 0.6         # seconds a track survives unseen
TWICE = 1.0        # metres between two tracks that are really one player
STITCH = 4.0       # seconds between two pieces that may still be one player


def match(cost, limit):
    """Cheapest one-to-one pairs under the limit."""
    if 0 in cost.shape:
        return []
    rows, cols = linear_sum_assignment(np.minimum(cost, limit * 1000))
    return [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= limit]


def lab(rgb):
    return cv2.cvtColor(np.float32([[rgb]]) / 255, cv2.COLOR_RGB2LAB)[0, 0]


def on_pitch(camera, boxes):
    """Boxes to people: arrays of position, uncertainty in metres and Lab colour, plus shirt numbers."""
    if not boxes:
        return np.empty((0, 2)), np.empty(0), np.empty((0, 3)), []
    ground = camera.to_ground([((b[0] + b[2]) / 2, b[3]) for b in boxes])
    # A pixel covers more floor the further away it is
    error = 0.1 + FOOT_PX * np.sum((ground - camera.centre[:2]) ** 2, axis=1) / (camera.K[0, 0] * camera.centre[2])
    ok = (ground > (-1, -1)).all(1) & (ground < (LENGTH + 1, WIDTH + 1)).all(1)
    colour = np.array([lab(b[5]) for b in boxes])
    return ground[ok], error[ok], colour[ok], [b[6] for b, k in zip(boxes, ok) if k]


def gap(a, b):
    """1 is as far apart as two views of the same person can be. Different shirts add to it."""
    allowed = 1 + 2.5 * np.hypot(a[1][:, None], b[1][None])
    return (np.linalg.norm(a[0][:, None] - b[0][None], axis=2) / np.minimum(allowed, 3)
            + np.linalg.norm(a[2][:, None] - b[2][None], axis=2) / (2 * COLOUR))


def combine(left, right):
    """One list of people from two cameras, trusting the nearer camera more."""
    pairs = match(gap(left, right), 1.0)
    alone = [np.setdiff1d(np.arange(len(v[0])), [p[k] for p in pairs]).astype(int) for k, v in enumerate((left, right))]
    i, j = np.array(pairs, int).reshape(-1, 2).T
    a, b = 1 / left[1][i] ** 2, 1 / right[1][j] ** 2
    share = (a / (a + b))[:, None]
    merged = share * left[0][i] + (1 - share) * right[0][j], (a + b) ** -0.5, (left[2][i] + right[2][j]) / 2
    numbers = [left[3][m] or right[3][n] for m, n in pairs] + [v[3][k] for v, rest in zip((left, right), alone) for k in rest]
    return *(np.concatenate([m, u[alone[0]], v[alone[1]]]) for m, u, v in zip(merged, left, right)), numbers


class Track:
    def __init__(self):
        self.times, self.points, self.errors, self.colours, self.numbers = [], [], [], [], Counter()

    def add(self, t, people, i):
        self.times.append(t), self.points.append(people[0][i]), self.errors.append(people[1][i]), self.colours.append(people[2][i])
        if people[3][i]:
            self.numbers[people[3][i]] += 1

    def predict(self, t, fps):
        """Carry on at the speed of the last half second."""
        k = min(len(self.times), int(fps / 2))
        if k < 5:
            return self.points[-1]
        half = k // 2
        old, new = np.mean(self.points[-k:-half], axis=0), np.mean(self.points[-half:], axis=0)
        middle = (np.mean(self.times[-k:-half]), np.mean(self.times[-half:]))
        velocity = (new - old) / (middle[1] - middle[0])
        fastest = MAX_SPEED / fps
        velocity *= min(1, fastest / max(np.linalg.norm(velocity), 1e-9))
        return new + velocity * (t - middle[1])

    @property
    def colour(self):
        return np.median(self.colours, axis=0)

    @property
    def number(self):
        """The shirt number, once at least three reads agree and they are the majority."""
        if not self.numbers:
            return None
        value, votes = self.numbers.most_common(1)[0]
        return value if votes >= 3 and votes > sum(self.numbers.values()) / 2 else None


def follow(frames, fps):
    live, done = [], []
    for t, people in enumerate(frames):
        done += [k for k in live if t - k.times[-1] > LOST * fps]
        live = [k for k in live if t - k.times[-1] <= LOST * fps]
        guesses = (np.array([k.predict(t, fps) for k in live]).reshape(-1, 2), np.array([min(0.2 + 1.5 * (t - k.times[-1]) / fps, 0.8) for k in live]),
                   np.array([np.mean(k.colours[-10:], axis=0) for k in live]).reshape(-1, 3))
        pairs = match(gap(guesses, people), 1.0)
        for i, j in pairs:
            live[i].add(t, people, j)
        for j in set(range(len(people[0]))) - {j for _, j in pairs}:
            live.append(Track())
            live[-1].add(t, people, j)
    return [k for k in done + live if len(k.times) >= fps / 3]  # shorter ones are noise


def join_cost(a, b, fps):
    """How far apart two pieces of track are, or None if they cannot be one player. `a` starts first."""
    if np.linalg.norm(a.colour - b.colour) > COLOUR or (a.number and b.number and a.number != b.number):
        return None
    wait = (b.times[0] - a.times[-1]) / fps
    if wait > 0:
        distance = np.linalg.norm(a.points[-1] - b.points[0])
        return distance + wait if wait <= STITCH and distance <= MAX_SPEED * wait + 1 else None
    # Both exist at once: one player counted twice stays in one place, two players do not
    t = np.arange(b.times[0], min(a.times[-1], b.times[-1]) + 1)
    where = [np.array([np.interp(t, k.times, np.array(k.points)[:, c]) for c in (0, 1)]) for k in (a, b)]
    distance = np.median(np.linalg.norm(where[0] - where[1], axis=0))
    return distance if distance < TWICE else None


def join(a, b):
    out = Track()
    order = np.argsort(a.times + b.times, kind="stable")
    for name in ("times", "points", "errors", "colours"):
        both = getattr(a, name) + getattr(b, name)
        setattr(out, name, [both[i] for i in order])
    out.numbers = a.numbers + b.numbers
    return out


def stitch(tracks, fps):
    """Join pieces of the same player, closest first. Never joins two different numbers or shirt colours."""
    tracks = list(tracks)
    while True:
        tracks.sort(key=lambda k: k.times[0])
        options = [(c, i, j) for i, a in enumerate(tracks) for j, b in enumerate(tracks[i + 1:], i + 1)
                   if (c := join_cost(a, b, fps)) is not None]
        if not options:
            return tracks
        _, i, j = min(options)
        joined = join(tracks[i], tracks[j])
        tracks = [k for n, k in enumerate(tracks) if n not in (i, j)] + [joined]


def teams(tracks):
    """Split shirts into two colours. Team A wears the lighter one. Anyone far from both, such as the referee, gets no team."""
    colours = np.array([k.colour for k in tracks])
    if len(tracks) < 2:
        return ["A"] * len(tracks)
    weights = [len(k.times) for k in tracks]
    distance = np.minimum(np.linalg.norm(colours[:, None] - colours[None], axis=2), COLOUR)  # an odd shirt cannot pull a team towards it
    # The two shirts that leave everyone else closest to one of them
    a, b = min(combinations(range(len(tracks)), 2), key=lambda p: np.dot(weights, np.minimum(distance[p[0]], distance[p[1]])))
    if colours[a, 0] < colours[b, 0]:
        a, b = b, a
    return [None if min(d[a], d[b]) >= COLOUR else "A" if d[a] <= d[b] else "B" for d in distance]


def line_up(left, right):
    """Boxes end slightly below the feet, so each camera puts people too close to itself. Move the two views together."""
    apart = [r[0][j] - l[0][i] for l, r in zip(left, right) for i, j in match(gap(l, r), 1.0)]
    half = np.median(apart, axis=0) / 2 if apart else np.zeros(2)
    return [(l[0] + half, *l[1:]) for l in left], [(r[0] - half, *r[1:]) for r in right]


def track(cameras, detections, fps):
    views = [[on_pitch(camera, boxes) for boxes in view] for camera, view in zip(cameras, detections)]
    frames = [combine(a, b) for a, b in zip(*line_up(*views))] if len(views) == 2 else views[0]
    tracks = stitch(follow(frames, fps), fps)
    out = []
    for i, (k, team) in enumerate(zip(tracks, teams(tracks)), 1):
        path = np.full((len(frames), 2), np.nan)
        noise = np.ones(len(frames))
        path[k.times], noise[k.times] = k.points, k.errors
        position, speed = smooth(path, noise, fps, acceleration=6.0)
        out.append({"id": i, "team": team, "number": k.number, "position": position, "speed": speed})
    return out
