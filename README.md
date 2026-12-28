# Futsal match analysis

Two fixed cameras in, a full match report out: where every player and the ball were, in metres, plus passes, shots, goals and possession.

![3D replay of a simulated match, with a shot on its way to the goal](docs/replay.png)

I first built a system like this for a client. This is a new version written from scratch, with no client code, footage or data. The match shown here is simulated.

## Try it

Needs Python 3.11 or newer. No video or GPU required.

```
pip install -r requirements.txt
python -m futsal demo
```

This makes a one-minute match, films it with two virtual 4K cameras, runs the analysis and compares the result with the truth. Open `out/replay.html` to watch it in 3D. The page loads Three.js from the web, so it needs an internet connection.

## How it works

1. **Calibrate.** You click known points on the pitch, such as corners and goalposts. From these the code works out where each camera is, so pixels become metres.
2. **Detect.** Several YOLO models look for the ball, and one looks for players. Weak detections are kept on purpose.
3. **Vote.** Detections in the same place count as one candidate, and it scores higher when more models agree.
4. **Triangulate.** Each camera says the ball is somewhere along a line. Where the two lines meet is its position, including height.
5. **Choose a path.** A search over the whole match picks the most likely route for the ball and rejects impossible jumps. This works because the match has already been played, so later frames can explain earlier ones.
6. **Smooth.** A Kalman filter runs forwards and then backwards, which removes noise without adding delay.
7. **Follow players.** Both cameras are merged on one map. Teams come from shirt colour, and shirt numbers from repeated readings.
8. **Find events.** Control of the ball gives possession and passes. Speed and direction give shots and goals.

Everything ends up in one file, `match.json`, which the 3D replay and the Rerun inspector read.

## Results on simulated matches

Ten one-minute matches, not used to tune the code:

| | Found | Wrong |
|---|---|---|
| Ball position | 99.4% of frames in play | typical error 3 to 4 cm |
| Player position | 11 people, 11 tracks in 9 of 10 matches | typical error 3 to 5 cm |
| Passes | 133 of 151 | 8 |
| Turnovers | 36 of 40 | 23 |
| Shots | 23 of 24 | 4 |
| Goals | 10 of 11 | 0 |

The simulated ball detectors are set to miss often: the first one sees the ball in about 61% of frames. The simulation also adds false alarms, hidden players and misread shirt numbers.

**These numbers show that the method works, not how it would do on real footage.** For that, see the next section.

## Results on a real match

I found no public two-camera futsal footage, so I tested on football: two facing Full HD cameras from the ISSIA dataset, with the ball marked by hand. Both clips are short.

| | Clip 1, used to fix the code | Clip 2, code locked first |
|---|---|---|
| Length | 60 frames, 2.4 s | 184 frames, 7.4 s |
| Best YOLO model saw the ball | 100% and 95% of frames | 99% and 100% of frames |
| **Ball position found in 3D** | 60 of 60 frames | **97 of 174 frames (56%)** |
| Typical distance from the marked ball | 3 cm | 8 cm |
| 95% of found positions within | 12 cm | 13 cm |

**Clip 2 is the fair test, and it lost the ball in 44% of frames.** YOLO was not the problem. When the ball was near the edge of the picture, the two cameras disagreed about where it was by more than the 12 pixels the code allows, so it threw the pair away. The hand-marked positions disagree in the same way, which points to lens distortion or camera calibration. Raising the limit to 25 pixels finds all 174, but I only learned that from this clip, so it is not a test result and the code still uses 12.

Not measured on real video: passes, shots, goals, player positions and whether each player keeps the same identity. In clip 2 the code made 27 player tracks in 7 seconds, so some players were probably split. The 3D reference uses the same camera calibration as the code, so these distances leave out calibration error.

To repeat the test, see [`benchmarks/issia.py`](benchmarks/issia.py). The footage is for non-commercial research only and is not included or shown here.

Sources: T. D'Orazio, M. Leo, N. Mosca, P. Spagnolo and P. L. Mazzeo, "A Semi-Automatic System for Ground Truth Generation of Soccer Video Sequences", AVSS 2009. Camera calibration, 3D ball positions and the football ball detector come from [SoccerNet-v3D](https://github.com/mguti97/SoccerNet-v3D) by Gutiérrez-Pérez and Agudo, 2025.

## Use your own footage

Put `left.mp4` and `right.mp4` in a folder. Both need the same frame rate. Copy `match.config.example.json` there as `match.config.json`, then:

```
pip install -r requirements-video.txt
python -m futsal annotate my-match
python -m futsal detect my-match
python -m futsal analyse my-match
python -m futsal review my-match
```

- `skip` in the config drops frames from the start of a video, so both begin at the same moment.
- `number model` is an optional YOLO classifier whose class names are shirt numbers. Without one, players have no numbers and are easier to mix up.
- `python -m futsal inspect my-match` opens the 3D positions in Rerun, for debugging.

![Review video: both cameras above a map of the pitch](docs/review.png)

## Limits

- Tested on about 10 seconds of real football and no real futsal.
- A defender standing next to the ball can be counted as a turnover.
- Teams are assumed to keep the same end. Analyse each half separately.
- A goalkeeper in a different colour may end up with no team.
- Lens distortion is not corrected. Near the edge of the picture this can lose the ball.

## Tests

```
python -m pytest
```
