"""Open match.json in Rerun to debug the 3D positions frame by frame. Needs requirements-video.txt."""
import rerun as rr

COLOURS = {"A": (248, 244, 238), "B": (166, 206, 58), None: (125, 121, 129)}
BALL = {"two cameras": (255, 180, 60), "one camera": (255, 110, 60), "filled": (150, 150, 150)}  # how it was found


def log(match, save=None):
    rr.init("futsal match", spawn=save is None)
    if save:
        rr.save(str(save))
    rr.log("pitch", rr.LineStrips3D(match["pitch"]["lines"], colors=(110, 106, 114)), static=True)
    for t in range(match["frames"]):
        rr.set_time("match time", duration=t / match["fps"])
        here = [p for p in match["players"] if p["position"][t]]
        rr.log("players", rr.Points3D([(*p["position"][t], 0.9) for p in here], radii=0.3, colors=[COLOURS[p["team"]] for p in here],
                                      labels=[f"{p['team'] or 'Referee'} {p['number'] or ''}" for p in here]))
        ball = match["ball"]["position"][t]
        rr.log("ball", rr.Points3D([ball], radii=0.12, colors=[BALL[match["ball"]["source"][t]]]) if ball else rr.Clear(recursive=False))
        rr.log("ball_speed", rr.Scalars(match["ball"]["speed"][t] or 0))
