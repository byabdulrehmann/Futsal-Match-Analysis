"""Camera calibration from clicked pitch points, and the geometry between pixels and metres."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from .pitch import KEYPOINTS, LENGTH, WIDTH

GAP = 5.0    # pixels. Pairs that miss by much more than this hardly count, as they may not be the same object
HOLD = 2.0   # pixels a camera may shift the pitch markings before it costs as much as the ball


class Camera:
    def __init__(self, K, R, t, size):
        self.K, self.R, self.t, self.size = np.asarray(K, float), np.asarray(R, float), np.asarray(t, float).reshape(3), size
        self.P = self.K @ np.c_[self.R, self.t]
        self.centre = -self.R.T @ self.t

    @classmethod
    def look_at(cls, centre, target, focal, size):
        forward = np.subtract(target, centre, dtype=float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, (0, 0, 1.0))
        right /= np.linalg.norm(right)
        R = np.array([right, np.cross(forward, right), forward])
        K = [[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]]
        return cls(K, R, -R @ np.asarray(centre, float), size)

    @classmethod
    def from_points(cls, points, size):
        """Fit focal length and pose to {keypoint name: (x, y)}. Assumes little lens distortion."""
        unknown = set(points) - set(KEYPOINTS)
        if unknown:
            raise ValueError(f"unknown keypoints: {sorted(unknown)}")
        if len(points) < 6:
            raise ValueError(f"need at least 6 keypoints, got {len(points)}")
        world = np.array([KEYPOINTS[n] for n in points], np.float32)
        pixels = np.array(list(points.values()), np.float32)
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
                 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        best = None
        for scale in (0.5, 0.8, 1.2, 2.0):  # the fit needs a rough focal length to start from
            guess = np.array([[scale * size[0], 0, size[0] / 2], [0, scale * size[0], size[1] / 2], [0, 0, 1]])
            error, K, _, r, t = cv2.calibrateCamera([world], [pixels], tuple(size), guess, None, flags=flags)
            if best is None or error < best[0]:
                best = error, K, cv2.Rodrigues(r[0])[0], t[0]
        camera = cls(*best[1:], size)
        camera.error = float(best[0])
        return camera

    def moved(self, change):
        """This camera after a small turn (3 numbers), shift in metres (3) and relative zoom (1)."""
        R = cv2.Rodrigues(np.array(change[:3], float))[0] @ self.R
        K = self.K * [[1 + change[6]], [1 + change[6]], [1]]
        K[:2, 2] = self.K[:2, 2]
        return Camera(K, R, -R @ (self.centre + change[3:6]), self.size)

    def project(self, points):
        """Metres to pixels. Points behind the camera become NaN."""
        q = np.atleast_2d(points) @ self.P[:, :3].T + self.P[:, 3]
        depth = np.where(q[:, 2:] > 0.1, q[:, 2:], np.nan)
        return q[:, :2] / depth

    def rays(self, pixels):
        """Unit directions, in pitch coordinates, from the camera through each pixel."""
        d = np.c_[np.atleast_2d(pixels), np.ones(len(np.atleast_2d(pixels)))] @ np.linalg.inv(self.K).T @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def to_ground(self, pixels):
        """Pixels to (x, y) on the pitch, for things that touch the floor. NaN above the horizon."""
        d = self.rays(pixels)
        s = np.where(d[:, 2] < -1e-6, -self.centre[2] / np.minimum(d[:, 2], -1e-6), np.nan)
        return self.centre[:2] + s[:, None] * d[:, :2]


def triangulate(a, b, pa, pb):
    """Midpoint of the closest approach between matching rays, and the worst reprojection error in pixels."""
    da, db = a.rays(pa), b.rays(pb)
    w, dot = a.centre - b.centre, (da * db).sum(1)
    scale = np.maximum(1 - dot ** 2, 1e-9)
    sa = (dot * (db @ w) - da @ w) / scale
    sb = (db @ w - dot * (da @ w)) / scale
    points = (a.centre + sa[:, None] * da + b.centre + sb[:, None] * db) / 2
    error = np.maximum(np.linalg.norm(a.project(points) - pa, axis=1), np.linalg.norm(b.project(points) - pb, axis=1))
    return points, np.nan_to_num(error, nan=np.inf)


def align(a, b, pa, pb):
    """Fine-tune two calibrations so that rays through the same object, seen by both, really meet.

    Both cameras are held to where they put the pitch, so the correction stays small.
    """
    def ground(camera):
        grid = np.stack(np.meshgrid(*(np.linspace(0, s, 7) for s in camera.size)), -1).reshape(-1, 2)
        xy = camera.to_ground(grid)
        on = (xy > -2).all(1) & (xy < (LENGTH + 2, WIDTH + 2)).all(1)
        return np.c_[xy[on], np.zeros(on.sum())], grid[on]

    pitch = [ground(a), ground(b)]
    unit = np.array([0.01] * 3 + [1.0] * 3 + [0.05])  # typical size of each change

    def misses(change):
        now = [c.moved(v * unit) for c, v in zip((a, b), change.reshape(2, 7))]
        points, _ = triangulate(*now, pa, pb)
        gap = np.r_[now[0].project(points) - pa, now[1].project(points) - pb].ravel()
        held = np.concatenate([(c.project(p) - q).ravel() / np.sqrt(len(q)) for c, (p, q) in zip(now, pitch)])
        return np.nan_to_num(np.r_[np.arctan(gap / GAP) * np.sqrt(300 / len(pa)), held / HOLD, 0.1 * change], nan=10.0)

    best = least_squares(misses, np.zeros(14)).x.reshape(2, 7)
    return [c.moved(v * unit) for c, v in zip((a, b), best)]
