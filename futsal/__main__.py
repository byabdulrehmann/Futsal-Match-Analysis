"""python -m futsal demo | annotate | detect | analyse | review | inspect, then the match folder."""
import argparse
import json
from pathlib import Path

from . import match, simulate


def analyse(folder):
    cameras, detections = match.load(folder)
    result = match.analyse(cameras, detections)
    data = match.save(result, folder / "match.json")
    page = Path(__file__).with_name("replay.html").read_text(encoding="utf8")
    # "</" inside the data would close the script tag early
    (folder / "replay.html").write_text(page.replace("__MATCH__", json.dumps(data).replace("</", "<\\/")), encoding="utf8")
    print(match.report(result))
    print(f"\nOpen {folder / 'replay.html'} in a browser to watch it in 3D")
    return cameras, result


def demo(folder, seconds):
    folder.mkdir(parents=True, exist_ok=True)
    calibration, detections, truth = simulate.match(seconds)
    (folder / "calibration.json").write_text(json.dumps(calibration), encoding="utf8")
    (folder / "detections.json").write_text(json.dumps(detections), encoding="utf8")
    for side, camera in zip(("left", "right"), truth["cameras"]):
        simulate.video(folder / f"{side}.mp4", camera, truth, detections["fps"])
    _, result = analyse(folder)
    s = simulate.score(result, truth)
    print(f"\nChecked against the simulated match\n"
          f"Ball: one detector saw it in {s['one detector']:.1%} of frames, the system placed it in {s['ball found']:.1%}\n"
          f"Ball error: {s['ball median error'] * 100:.0f} cm typical, {s['ball 95% error'] * 100:.0f} cm in the worst 5%\n"
          f"Players: {s['people tracked']} tracks for {len(truth['players'])} people, {s['player median error'] * 100:.0f} cm typical error")
    for kind in ("pass", "turnover", "shot"):
        hit, real, reported = s[kind]
        print(f"{kind.capitalize():9} {hit} of {real} found, {reported - hit} reported that did not happen")


def main():
    parser = argparse.ArgumentParser(prog="futsal", description=__doc__)
    parser.add_argument("command", choices=["demo", "annotate", "detect", "analyse", "review", "inspect"])
    parser.add_argument("folder", type=Path, nargs="?", default=Path("out"))
    parser.add_argument("--seconds", type=int, default=60, help="length of the demo match")
    args = parser.parse_args()
    if args.command == "demo":
        demo(args.folder, args.seconds)
    elif args.command == "annotate":
        from . import annotate
        annotate.run(args.folder)
    elif args.command == "detect":
        from . import detect
        detect.run(args.folder)
    elif args.command == "analyse":
        analyse(args.folder)
    elif args.command == "review":
        from . import review
        config = args.folder / "match.config.json"
        skip = json.loads(config.read_text(encoding="utf8")).get("skip") if config.exists() else None
        review.write(args.folder, *analyse(args.folder), skip)
    else:
        from . import inspect3d
        inspect3d.log(json.loads((args.folder / "match.json").read_text(encoding="utf8")))


if __name__ == "__main__":
    main()
