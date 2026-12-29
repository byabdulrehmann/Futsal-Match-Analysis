"""The whole analysis: calibration and detections in, one match.json out. Every viewer reads that file."""
import json
from pathlib import Path

import numpy as np

from . import ball, events, pitch, players
from .camera import Camera


def filmed(folder):
    """The cameras a match folder has video from. The right one is optional."""
    return ("left", "right") if (Path(folder) / "right.mp4").exists() else ("left",)


def load(folder):
    """Read calibration.json and detections.json from a match folder."""
    folder = Path(folder)
    calibration = json.loads((folder / "calibration.json").read_text(encoding="utf8"))
    detections = json.loads((folder / "detections.json").read_text(encoding="utf8"))
    cameras = [Camera.from_points(calibration[side]["points"], calibration[side]["size"]) for side in ("left", "right") if side in calibration]
    return cameras, detections


def analyse(cameras, detections):
    fps = detections["fps"]
    views = [detections[side] for side in ("left", "right") if side in detections]
    if len(views) != len(cameras):
        raise ValueError(f"{len(cameras)} calibrated cameras but detections from {len(views)}; run annotate and detect again")
    n = min(map(len, views))
    if n < fps:
        raise ValueError("need at least one second of video from every camera")
    position, speed, source = ball.track(cameras, [[f["ball"] for f in v[:n]] for v in views], fps)
    people = players.track(cameras, [[f["players"] for f in v[:n]] for v in views], fps)
    if not people:
        raise ValueError("no players found on the pitch; check the calibration")
    found, held = events.find(position, people, fps)
    return {"fps": fps, "frames": n, "ball": {"position": position, "speed": speed, "source": source},
            "players": people, "events": found, "stats": events.stats(people, found, held, fps)}


def save(match, path):
    """NaN has no place in JSON, so a missing position is written as null."""
    def clean(a):
        return [None if np.isnan(row).any() else np.round(row, 2).tolist() for row in np.asarray(a)]
    data = {**match, "pitch": {"length": pitch.LENGTH, "width": pitch.WIDTH, "lines": [np.round(k, 2).tolist() for k in pitch.lines()]},
            "ball": {"position": clean(match["ball"]["position"]), "speed": clean(match["ball"]["speed"]),
                     "source": match["ball"]["source"].tolist()},
            "players": [{**p, "position": clean(p["position"]), "speed": clean(p["speed"])} for p in match["players"]]}
    Path(path).write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    return data


def report(match):
    source = match["ball"]["source"]
    share = lambda *names: np.isin(source, names).mean()
    lines = [f"{match['frames'] / match['fps']:.0f} seconds, {len(match['players'])} people",
             f"Ball position in {share('two cameras', 'one camera', 'filled'):.1%} of frames "
             f"(two cameras {share('two cameras'):.1%}, one camera {share('one camera'):.1%}, filled in {share('filled'):.1%})", "",
             f"{'Team':6}{'Ball':>7}{'Passes':>8}{'Lost':>6}{'Shots':>7}{'Goals':>7}{'Metres':>9}"]
    for k, t in match["stats"]["teams"].items():
        lines.append(f"{k:6}{t['possession']:>7.0%}{t['passes']:>8}{t['turnovers']:>6}{t['shots']:>7}{t['goals']:>7}{t['distance']:>9.0f}")
    lines += ["", f"{'Player':>6}{'Team':>6}{'Shirt':>7}{'Metres':>9}{'Top m/s':>9}{'Passes':>8}{'Shots':>7}"]
    for p in match["stats"]["players"]:
        lines.append(f"{p['id']:>6}{p['team'] or '-':>6}{p['number'] or '-':>7}{p['distance']:>9.0f}{p['top speed']:>9.1f}{p['passes']:>8}{p['shots']:>7}")
    return "\n".join(lines)
