"""Pitch in metres: x runs goal to goal (0 to 40), y across (0 to 20), z up."""
import numpy as np

LENGTH, WIDTH = 40.0, 20.0
GOAL_WIDTH, GOAL_HEIGHT = 3.0, 2.0
POST_LOW, POST_HIGH = WIDTH / 2 - GOAL_WIDTH / 2, WIDTH / 2 + GOAL_WIDTH / 2

# Points a person can click in a camera frame. The crossbar ends are off the ground, which fixes the camera height.
KEYPOINTS = {
    "corner left near": (0, 0, 0), "corner left far": (0, WIDTH, 0),
    "corner right near": (LENGTH, 0, 0), "corner right far": (LENGTH, WIDTH, 0),
    "halfway near": (LENGTH / 2, 0, 0), "halfway far": (LENGTH / 2, WIDTH, 0), "centre spot": (LENGTH / 2, WIDTH / 2, 0),
    "penalty spot left": (6, WIDTH / 2, 0), "penalty spot right": (LENGTH - 6, WIDTH / 2, 0),
    "left post near": (0, POST_LOW, 0), "left post far": (0, POST_HIGH, 0),
    "left bar near": (0, POST_LOW, GOAL_HEIGHT), "left bar far": (0, POST_HIGH, GOAL_HEIGHT),
    "right post near": (LENGTH, POST_LOW, 0), "right post far": (LENGTH, POST_HIGH, 0),
    "right bar near": (LENGTH, POST_LOW, GOAL_HEIGHT), "right bar far": (LENGTH, POST_HIGH, GOAL_HEIGHT),
}


def lines():
    """Pitch markings and goals as 3D polylines, for drawing."""
    def arc(cx, cy, r, a, b):
        t = np.radians(np.linspace(a, b, 24))
        return np.c_[cx + r * np.cos(t), cy + r * np.sin(t), 0 * t]
    out = [np.array([(0, 0, 0), (LENGTH, 0, 0), (LENGTH, WIDTH, 0), (0, WIDTH, 0), (0, 0, 0)], float),
           np.array([(LENGTH / 2, 0, 0), (LENGTH / 2, WIDTH, 0)], float), arc(LENGTH / 2, WIDTH / 2, 3, 0, 360)]
    for x, side in ((0, 1), (LENGTH, -1)):
        low, high = (-90, 0) if side == 1 else (270, 180)
        out.append(np.vstack([arc(x, POST_LOW, 6, low, high), arc(x, POST_HIGH, 6, high, high + (90 if side == 1 else -90))]))
        out.append(np.array([(x, POST_LOW, 0), (x, POST_LOW, GOAL_HEIGHT), (x, POST_HIGH, GOAL_HEIGHT), (x, POST_HIGH, 0)], float))
    return out
