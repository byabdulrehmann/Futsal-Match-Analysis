"""Ball: merge several detectors, triangulate, pick one consistent path, then smooth it in both directions."""
import numpy as np

from .camera import align, triangulate
from .pitch import LENGTH, WIDTH

MERGE_PX = 14        # detections closer than this are the same object
MAX_REPROJECTION = 12  # pixels, for a pair of detections to be one ball
MAX_SPEED = 40.0     # m/s. Faster than any futsal shot, so faster means a wrong detection
MAX_GAP = 1.0        # seconds without a detection that may still be bridged
STATIC_SHARE = 0.25  # something seen at one pixel this often is a mark on the floor, not the ball


def merge(detections):
    """Cross-model voting. [(x, y, confidence, model)] to an array of (x, y, score)."""
    rest = sorted(detections, key=lambda d: -d[2])
    out = []
    while rest:
        head = rest[0]
        near = [d for d in rest if np.hypot(d[0] - head[0], d[1] - head[1]) <= MERGE_PX]
        rest = [d for d in rest if d not in near]
        best = {}
        for d in near:  # one vote per model
            best.setdefault(d[3], d)
        votes = list(best.values())
        weight = np.array([d[2] for d in votes])
        xy = np.average([d[:2] for d in votes], axis=0, weights=weight)
        out.append((*xy, 1 - np.prod(1 - weight)))
    return np.array(out).reshape(-1, 3)


def drop_static(frames):
    """Remove candidates that sit on the same pixel for much of the match, like a penalty spot."""
    cell = MERGE_PX
    counts = {}
    for f in frames:
        for key in {(int(x // cell), int(y // cell)) for x, y, _ in f}:
            counts[key] = counts.get(key, 0) + 1
    limit = max(STATIC_SHARE * len(frames), 100)  # a real ball can also rest for a few seconds
    def moving(x, y):
        i, j = int(x // cell), int(y // cell)
        return sum(counts.get((i + a, j + b), 0) for a in (-1, 0, 1) for b in (-1, 0, 1)) < limit
    return [np.array([c for c in f if moving(c[0], c[1])]).reshape(-1, 3) for f in frames]


def line_up(cameras, detections):
    """Fine-tune both calibrations with the best ball candidate of each frame, where the two cameras roughly agree."""
    best = [[f[f[:, 2].argmax(), :2] if len(f) else (np.nan, np.nan) for f in map(merge, d)] for d in detections]
    left, right = np.array(best[0]), np.array(best[1])
    pair = ~np.isnan(left[:, 0] + right[:, 0])
    left, right = left[pair], right[pair]
    if not len(left):
        return cameras
    near = triangulate(*cameras, left, right)[1] < 0.02 * cameras[0].size[0]
    left, right = left[near], right[near]
    if len(left) < 25:  # too few to trust
        return cameras
    step = len(left) // 2000 + 1
    return align(*cameras, left[::step], right[::step])


def candidates_3d(cameras, aligned, left, right):
    """Every pair of detections in one frame that could be a real ball. Rows of (x, y, z, score).

    The aligned cameras decide what belongs together. The original ones give the position, as they were measured on the pitch.
    """
    if not len(left) or not len(right):
        return np.empty((0, 4))
    i, j = np.indices((len(left), len(right))).reshape(2, -1)
    points, _ = triangulate(*cameras, left[i, :2], right[j, :2])
    _, error = triangulate(*aligned, left[i, :2], right[j, :2])
    x, y, z = points.T
    ok = (error < MAX_REPROJECTION) & (x > -4) & (x < LENGTH + 4) & (y > -4) & (y < WIDTH + 4) & (z > -0.4) & (z < 12)
    score = left[i, 2] + right[j, 2] - error / MAX_REPROJECTION
    return np.c_[points, score][ok]


def candidates_on_floor(camera, seen):
    """One camera cannot measure height, so every detection is placed on the floor. Rows of (x, y, z, score).

    shortcut: a ball in the air lands too far from the camera, use two cameras when height matters.
    """
    if not len(seen):
        return np.empty((0, 4))
    x, y = camera.to_ground(seen[:, :2]).T
    ok = (x > -4) & (x < LENGTH + 4) & (y > -4) & (y < WIDTH + 4)
    return np.c_[x, y, np.full(len(x), 0.1), 2 * seen[:, 2]][ok]  # doubled to match the score of two cameras


def best_path(frames, fps):
    """Choose at most one candidate a frame so the whole path is likely and physically possible."""
    reach = int(MAX_GAP * fps)
    total, back = [], []
    best_so_far = [(0.0, None)]  # best score of any path ending before frame t
    for t, now in enumerate(frames):
        score = now[:, 3] + best_so_far[-1][0] - 3.0  # start again after losing the ball, at a price
        prev = [best_so_far[-1][1]] * len(now)
        for gap in range(1, min(reach, t) + 1):
            old = frames[t - gap]
            if not len(old) or not len(now):
                continue
            distance = np.linalg.norm(now[:, None, :3] - old[None, :, :3], axis=2)
            cost = 0.1 * (gap - 1) + 0.05 * distance
            link = np.where(distance <= MAX_SPEED * gap / fps + 0.3, total[t - gap] - cost, -np.inf)
            k = link.argmax(1)
            value = now[:, 3] + link[np.arange(len(now)), k]
            for i in np.flatnonzero(value > score):
                score[i], prev[i] = value[i], (t - gap, k[i])
        total.append(score)
        back.append(prev)
        top = best_so_far[-1]
        if len(now) and score.max() > top[0]:
            top = float(score.max()), (t, int(score.argmax()))
        best_so_far.append(top)
    path = np.full((len(frames), 3), np.nan)
    node = best_so_far[-1][1]
    while node is not None:
        t, i = node
        path[t] = frames[t][i, :3]
        node = back[t][i]
    return path


def add_single_view(cameras, views, path, fps):
    """Where only one camera saw the ball, use the point on its ray nearest to the path on either side."""
    known = np.flatnonzero(~np.isnan(path[:, 0]))
    out, used = path.copy(), np.zeros(len(path), bool)
    for t in np.flatnonzero(np.isnan(path[:, 0])):
        k = np.searchsorted(known, t)
        if k in (0, len(known)) or known[k] - known[k - 1] > MAX_GAP * fps:
            continue
        a, b = known[k - 1], known[k]
        guess = path[a] + (path[b] - path[a]) * (t - a) / (b - a)
        best = 1.0  # metres from the guess
        for camera, view in zip(cameras, views):
            if not len(view[t]):
                continue
            d = camera.rays(view[t][:, :2])
            points = camera.centre + ((guess - camera.centre) @ d.T)[:, None] * d
            distance = np.linalg.norm(points - guess, axis=1)
            if distance.min() < best:
                best, out[t], used[t] = distance.min(), points[distance.argmin()], True
    return out, used


def smooth(path, noise, fps, acceleration=120.0):
    """Kalman filter forwards, then backwards (RTS). Uses the future too, so it adds no delay."""
    dt = 1 / fps
    F = np.array([[1, dt], [0, 1]])
    Q = acceleration ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    out, speed = np.full_like(path, np.nan), np.full(len(path), np.nan)
    known = np.flatnonzero(~np.isnan(path[:, 0]))
    if not len(known):
        return out, speed
    for run in np.split(known, np.flatnonzero(np.diff(known) > MAX_GAP * fps) + 1):
        a, n = run[0], run[-1] - run[0] + 1
        x, P = np.array([path[a], np.zeros(path.shape[1])]), np.diag([noise[a] ** 2, 15.0 ** 2])
        xs, Ps, xp, Pp = [], [], [], []
        for t in range(a, a + n):
            if t > a:
                x, P = F @ x, F @ P @ F.T + Q
            xp.append(x), Pp.append(P)
            if not np.isnan(path[t, 0]):
                gain = P[:, :1] / (P[0, 0] + noise[t] ** 2)
                x, P = x + gain * (path[t] - x[0]), P - gain @ P[:1]
            xs.append(x), Ps.append(P)
        for i in range(n - 2, -1, -1):
            C = Ps[i] @ F.T @ np.linalg.inv(Pp[i + 1])
            xs[i] = xs[i] + C @ (xs[i + 1] - xp[i + 1])
        xs = np.array(xs)
        out[a:a + n], speed[a:a + n] = xs[:, 0], np.linalg.norm(xs[:, 1], axis=1)
    return out, speed


def track(cameras, detections, fps):
    """Detections from one or two cameras to a 3D path, speed, and how each position was found."""
    views = [drop_static([merge(f) for f in d]) for d in detections]
    if len(cameras) == 1:
        path = best_path([candidates_on_floor(cameras[0], f) for f in views[0]], fps)
        position, speed = smooth(path, np.full(len(path), 0.3), fps)
        return position, speed, np.where(~np.isnan(path[:, 0]), "one camera", np.where(np.isnan(position[:, 0]), "", "filled"))
    aligned = line_up(cameras, detections)
    path = best_path([candidates_3d(cameras, aligned, a, b) for a, b in zip(*views)], fps)
    both = ~np.isnan(path[:, 0])
    path, one = add_single_view(cameras, views, path, fps)
    position, speed = smooth(path, np.where(one, 0.4, 0.08), fps)
    position[:, 2] = np.maximum(position[:, 2], 0.1)  # the ball cannot sink into the floor
    source = np.where(both, "two cameras", np.where(one, "one camera", np.where(np.isnan(position[:, 0]), "", "filled")))
    return position, speed, source
