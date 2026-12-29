import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from futsal import ball, detect, events, match, players, review, simulate
from futsal.camera import Camera, triangulate


@pytest.fixture(scope="module")
def analysed():
    calibration, detections, truth = simulate.match(40, seed=4)
    cameras = [Camera.from_points(calibration[s]["points"], calibration[s]["size"]) for s in ("left", "right")]
    return match.analyse(cameras, detections), truth


def test_calibration_recovers_the_camera():
    calibration, _, truth = simulate.match(2)
    for side, real in zip(("left", "right"), truth["cameras"]):
        camera = Camera.from_points(calibration[side]["points"], calibration[side]["size"])
        assert np.linalg.norm(camera.centre - real.centre) < 0.2
        assert camera.error < 5


def test_calibration_rejects_bad_points():
    with pytest.raises(ValueError, match="at least 6"):
        Camera.from_points({"centre spot": (1, 1)}, (100, 100))
    with pytest.raises(ValueError, match="unknown"):
        Camera.from_points({"nowhere": (1, 1)}, (100, 100))


def test_triangulation_and_ground_are_exact_without_noise():
    a, b = simulate.cameras()
    points = np.array([(20, 10, 0.1), (5, 15, 3.0), (33, 4, 1.2)], float)
    found, error = triangulate(a, b, a.project(points), b.project(points))
    assert np.allclose(found, points) and error.max() < 1e-6
    assert np.allclose(a.to_ground(a.project([(12, 7, 0)])), (12, 7))


def test_agreement_beats_one_confident_model():
    merged = ball.merge([(100, 100, 0.4, "a"), (104, 101, 0.4, "b"), (98, 99, 0.4, "c"), (500, 500, 0.6, "a"), (501, 500, 0.5, "a")])
    assert len(merged) == 2
    by_x = merged[merged[:, 0].argsort()]
    assert by_x[0, 2] == pytest.approx(1 - 0.6 ** 3) and by_x[1, 2] == pytest.approx(0.6)  # the same model votes once


def test_path_refuses_impossible_jumps():
    frames = [np.array([[0.4 * t, 10, 0.1, 1.0]]) for t in range(30)]
    frames[15] = np.vstack([frames[15], [35, 2, 0.1, 1.9]])  # stronger, but 29 metres away
    path = ball.best_path(frames, 25)
    assert np.allclose(path[:, 0], 0.4 * np.arange(30))


def test_smoothing_has_no_delay_and_leaves_long_gaps_empty():
    t = np.arange(100) / 25
    path = np.c_[8 * t, 5 + 0 * t, 0.1 + 0 * t]
    noisy = path + np.random.default_rng(0).normal(0, 0.05, path.shape)
    noisy[40:80] = np.nan
    out, speed = ball.smooth(noisy, np.full(100, 0.05), 25)
    assert np.isnan(out[41:79]).all()
    assert abs(np.nanmean(out[5:35, 0] - path[5:35, 0])) < 0.03
    assert np.nanmedian(speed) == pytest.approx(8, abs=0.5)


def test_ball_on_a_simulated_match(analysed):
    result, truth = analysed
    s = simulate.score(result, truth)
    assert s["one detector"] < 0.7 < 0.97 < s["ball found"]
    assert s["ball median error"] < 0.06 and s["ball 95% error"] < 0.15
    assert np.nanmax(result["ball"]["speed"]) < ball.MAX_SPEED


def test_players_keep_their_identity(analysed):
    result, truth = analysed
    s = simulate.score(result, truth)
    assert s["people tracked"] == 11 and s["players found"] > 0.98
    for p in truth["players"]:
        near = min(result["players"], key=lambda q: np.nanmean(np.linalg.norm(q["position"] - p["path"], axis=1)))
        assert (near["team"], near["number"]) == (p["team"], p["number"])
    kinds = [p["team"] for p in result["players"]]
    assert sorted(map(str, kinds)) == ["A"] * 5 + ["B"] * 5 + ["None"]


def test_events_on_a_simulated_match(analysed):
    result, truth = analysed
    s = simulate.score(result, truth)
    for kind in ("pass", "shot"):
        hit, real, reported = s[kind]
        assert hit >= 0.85 * real and reported - hit <= 2
    assert s["goals"][0] == s["goals"][1]


def test_shot_wide_is_not_a_goal():
    t = np.arange(40)[:, None] / 25
    path = lambda y: np.array([30, 10, 0.1]) + t * np.array([20, (y - 10) * 2, 0])
    assert events.shot(path(10.5), 0, True, 25)["goal"] is True
    assert events.shot(path(12.4), 0, True, 25)["goal"] is False
    assert events.shot(path(10.5), 0, False, 25) is None  # moving away from the other goal


def test_two_people_side_by_side_are_not_merged():
    people = lambda t: (np.array([(10 + t * 0.05, 5), (10 + t * 0.05, 6.6)]), np.full(2, 0.2), np.array([(80, 0, 0), (80, 0, 0)], float), ["4", "7"])
    tracks = players.stitch(players.follow([people(t) for t in range(60)], 25), 25)
    assert sorted(k.number for k in tracks) == ["4", "7"]


def test_saved_file_is_valid_json(analysed, tmp_path):
    match.save(analysed[0], tmp_path / "match.json")
    data = json.loads((tmp_path / "match.json").read_text())
    assert len(data["ball"]["position"]) == data["frames"] == 1000


def test_video_detection_with_a_stand_in_model(tmp_path):
    """Checks frame reading, class names, colour and skipping. A real YOLO model has the same interface."""
    path = tmp_path / "left.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[50:150, 100:140] = (0, 0, 220)  # a person in red
    for _ in range(10):
        writer.write(frame)
    writer.release()
    tensor = lambda v: SimpleNamespace(tolist=lambda: v)
    found = SimpleNamespace(names={0: "person", 32: "sports ball", 5: "bus"},
                            boxes=SimpleNamespace(xyxy=tensor([[100, 50, 140, 150], [200, 200, 210, 210], [0, 0, 9, 9]]), conf=tensor([0.9, 0.2, 0.9]), cls=tensor([0, 32, 5])))
    model = SimpleNamespace(predict=lambda *a, **k: [found])
    fps, out = detect.video(path, {"m": model}, model, skip=3)
    assert fps == 25 and len(out) == 7
    assert out[0]["ball"] == [(205, 205, 0.2, "m")]
    red, green, _ = out[0]["players"][0][5]
    assert red > 180 and green < 40 and len(out[0]["players"]) == 1
    with pytest.raises(FileNotFoundError):
        detect.video(tmp_path / "none.mp4", {}, model)


def test_a_ball_resting_for_two_seconds_is_kept():
    resting = [np.array([[500.0, 300.0, 0.9]])] * 50 + [np.array([[500.0 + 20 * t, 300.0, 0.9]]) for t in range(100)]
    assert all(len(f) for f in ball.drop_static(resting))


def test_a_bright_referee_does_not_become_a_team():
    def person(rgb):
        k = players.Track()
        k.times, k.colours = list(range(50)), [players.lab(rgb)] * 50
        return k
    shirts = [(225, 225, 230)] * 5 + [(60, 50, 90)] * 5 + [(200, 30, 30)] * 2
    assert players.teams([person(s) for s in shirts]) == ["A"] * 5 + ["B"] * 5 + [None] * 2


def test_views_that_disagree_about_the_feet_are_lined_up():
    where = np.array([[10.0, 5.0], [20.0, 12.0], [30.0, 8.0]])
    view = lambda shift: [(where + (0, shift), np.full(3, 0.3), np.full((3, 3), 50.0), [None] * 3)]
    left, right = players.line_up(view(-0.5), view(0.7))
    assert np.allclose(left[0][0], right[0][0])


def test_two_slightly_wrong_calibrations_are_made_to_agree():
    real = simulate.cameras()
    rng = np.random.default_rng(1)
    points = np.c_[rng.uniform(3, 37, 200), rng.uniform(2, 18, 200), rng.uniform(0.1, 2, 200)]
    pixels = [c.project(points) for c in real]
    wrong = [real[0], real[1].moved([0.012, -0.008, 0.01, 0.2, -0.2, 0.2, 0.02])]
    pixels[0][:20] += 30  # some pairs are not the same object
    views = [[[(*p, 0.8, "model")] for p in v] for v in pixels]
    gap = lambda cameras: np.median(triangulate(*cameras, *(v[20:] for v in pixels))[1])
    assert gap(wrong) > 5 and gap(ball.line_up(wrong, views)) < 1
    assert ball.line_up(wrong, [v[:10] for v in views]) is wrong  # too few to trust


def test_one_camera_is_enough_for_players_and_a_ball_on_the_floor(tmp_path):
    calibration, detections, truth = simulate.match(10, seed=4)
    simulate.video(tmp_path / "left.mp4", truth["cameras"][0], truth, 25)
    for name, data in (("calibration", calibration), ("detections", detections)):
        data.pop("right")
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    cameras, seen = match.load(tmp_path)
    result = match.analyse(cameras, seen)
    s = simulate.score(result, truth)
    assert len(cameras) == 1 and s["players found"] > 0.9 and s["player median error"] < 0.4
    low = truth["ball"][:, 2] < 0.2
    error = np.linalg.norm(result["ball"]["position"][low, :2] - truth["ball"][low, :2], axis=1)
    assert np.mean(error < 1) > 0.8
    review.write(tmp_path, cameras, result)
    video = cv2.VideoCapture(str(tmp_path / "review.mp4"))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 250 and video.get(cv2.CAP_PROP_FRAME_WIDTH) == 1280
    video.release()
    with pytest.raises(ValueError, match="1 calibrated cameras"):
        match.analyse(cameras, {**seen, "right": seen["left"]})
