"""Turn tracks into possession, passes, turnovers, shots and goals."""
import numpy as np

from .pitch import GOAL_HEIGHT, LENGTH, POST_HIGH, POST_LOW, WIDTH

CONTROL = 1.2      # metres from player to ball
CONTROL_HEIGHT = 1.5
CONTROL_TIME = 0.24  # seconds near the ball before it counts as control
SHOT_SPEED = 11.0  # m/s
SHOT_RANGE = 22.0  # metres from goal


def spells(ball, players, fps):
    """[(player index, first frame, last frame)] for each time a player controls the ball."""
    people = np.array([p["position"] for p in players])
    distance = np.linalg.norm(people - ball[None, :, :2], axis=2)
    distance[[p["team"] is None for p in players]] = np.inf  # the referee never has the ball
    distance = np.where(np.isnan(distance), np.inf, distance)
    nearest = distance.argmin(0)
    near = (distance.min(0) < CONTROL) & (ball[:, 2] < CONTROL_HEIGHT)
    owner = np.where(near, nearest, -1)
    out = []
    start = 0
    for t in range(1, len(owner) + 1):
        if t == len(owner) or owner[t] != owner[start]:
            if owner[start] >= 0 and t - start >= CONTROL_TIME * fps:
                if out and out[-1][0] == owner[start] and start - out[-1][2] < fps:
                    out[-1] = (out[-1][0], out[-1][1], t - 1)
                else:
                    out.append((int(owner[start]), start, t - 1))
            start = t
    return out


def attacking_right(players):
    """The team whose average position is further left is defending the left goal."""
    mean = {k: np.nanmean([np.nanmean(p["position"][:, 0]) for p in players if p["team"] == k] or [np.nan]) for k in "AB"}
    return "A" if mean["A"] < mean["B"] else "B"


def shot(ball, end, right, fps):
    """None, or a dict if the ball leaves frame `end` fast and on course for the goal."""
    window = ball[end:end + max(4, int(0.2 * fps)) + 1]
    if len(window) < 5 or np.isnan(window).any():
        return None
    velocity = (window[-1] - window[1]) * fps / (len(window) - 2)
    goal = LENGTH if right else 0.0
    ahead = (goal - window[1, 0]) / velocity[0] if velocity[0] else -1
    if np.linalg.norm(velocity) < SHOT_SPEED or not 0 < ahead < 2.5 or abs(goal - window[1, 0]) > SHOT_RANGE:
        return None
    if not POST_LOW - 1.5 < window[1, 1] + velocity[1] * ahead < POST_HIGH + 1.5:
        return None
    later = ball[end:end + int(2 * fps)]
    beyond = np.flatnonzero(later[:, 0] > LENGTH + 0.1 if right else later[:, 0] < -0.1)
    scored = False
    if len(beyond):
        _, y, z = later[beyond[0]]
        scored = bool(POST_LOW < y < POST_HIGH and z < GOAL_HEIGHT)
    return {"speed": round(float(np.linalg.norm(velocity)), 1), "goal": scored}


def find(ball, players, fps):
    right = attacking_right(players)
    held = spells(ball, players, fps)
    out = []
    for i, (who, _, end) in enumerate(held):
        player = players[who]
        event = {"time": round(end / fps, 2), "player": player["id"], "team": player["team"]}
        result = shot(ball, end, player["team"] == right, fps)
        if result:
            out.append({**event, "type": "shot", **result})
            continue
        if i + 1 == len(held):
            break
        to, start, _ = held[i + 1]
        flight = ball[end:start + 1]
        if to == who or np.isnan(flight[:, 0]).any() or start - end > 4 * fps:
            continue
        same = players[to]["team"] == player["team"]
        length = float(np.linalg.norm(ball[start, :2] - ball[end, :2]))
        if same and length < 2:
            continue
        out.append({**event, "type": "pass" if same else "turnover", "to": players[to]["id"], "length": round(length, 1)})
    return out, held


def stats(players, events, held, fps):
    """Totals for each player and each team."""
    time = {p["id"]: 0 for p in players}
    for who, a, b in held:
        time[players[who]["id"]] += (b - a + 1) / fps
    rows = []
    for p in players:
        mine = [e for e in events if e["player"] == p["id"]]
        speed = p["speed"][~np.isnan(p["speed"])]
        count = lambda kind: sum(e["type"] == kind for e in mine)
        rows.append({"id": p["id"], "team": p["team"], "number": p["number"],
                     "distance": round(float(speed.sum() / fps), 1), "top speed": round(float(np.percentile(speed, 99)), 1),
                     "on the ball": round(time[p["id"]], 1), "passes": count("pass"), "turnovers": count("turnover"),
                     "shots": count("shot"), "goals": sum(e.get("goal", False) for e in mine)})
    total = sum(r["on the ball"] for r in rows) or 1
    team = {k: {"possession": round(sum(r["on the ball"] for r in rows if r["team"] == k) / total, 3),
                **{f: round(sum(r[f] for r in rows if r["team"] == k), 1) for f in ("passes", "turnovers", "shots", "goals", "distance")}}
            for k in "AB"}
    return {"players": rows, "teams": team}
