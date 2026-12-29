# Futsal match analysis

Two fixed cameras in, a full match report out: where every player and the ball were, in metres, plus passes, shots, goals and possession.

![Three frames of a real handball match with a ring under each tracked player, above a map comparing them with the labelled positions](docs/real-handball.jpg)

*A real handball match filmed by one camera, from a clip the code had never seen. The frames are 5, 15 and 25 seconds in, cropped to the play. Orange rings are the people the code tracked. The map shows the middle frame: orange is where the code put them, white is where the dataset's labels put them. Video: TeamTrack, by Atom Scott and co-authors.*

I first built a system like this for a client. This is a new version written from scratch, with no client code, footage or data.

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
4. **Triangulate.** Each camera says the ball is somewhere along a line. Where the two lines meet is its position, including height. If the calibration is slightly off, the cameras are first fine-tuned to agree on which ball is which.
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

**These numbers show that the method works, not how it would do on real footage.** For that, see the next two sections.

## Results on a real football match, two cameras

![Map of a real football match: the ball path found by the code follows the hand-marked positions](docs/real-match.png)

*Seven seconds of a real football match, from a clip the code had never seen. Orange is the ball path the code found, and the white rings are the ball marked by hand. White and green dots are the two teams, and grey dots are people it put in neither team.*

I found no public two-camera futsal footage, so I tested on football: two facing Full HD cameras from the ISSIA dataset, with the ball marked by hand. All three clips are short and come from the same match.

| | Clip 1 | Clip 2 | Clip 3 |
|---|---|---|---|
| Role | used to fix the code | first fair test, before the calibration fix | **second fair test, after the fix** |
| Length | 60 frames, 2.4 s | 184 frames, 7.4 s | 184 frames, 7.4 s |
| Best YOLO model saw the ball, per camera | 100% and 95% of frames | 99% and 100% | 99% and 97% |
| **Ball position found in 3D** | 60 of 60 marked frames | **97 of 174 (56%)** | **165 of 165 (100%)** |
| Typical distance from the marked ball | 3 cm | 8 cm | 5 cm |
| 95% of found positions within | 12 cm | 13 cm | 11 cm |

**Clip 2 failed because the camera calibration is slightly off.** YOLO saw the ball, but the published camera angles and positions made the two cameras disagree by more than the 12 pixels the code allows, so it threw those frames away. Correcting lens distortion alone did not solve it. The code now fine-tunes the two cameras against each other, using the ball they both see, before it decides which detections belong together.

**Clip 3 is the fair test of that fix.** I chose it before writing the fix, kept it out of the work, and locked the code before running YOLO on it. The cameras disagree less here than in clip 2, so I also ran the old code on it: that put the ball within 1 m in 143 of 165 frames, against all 165 with the fix. On clip 2 the fixed code finds all 174, but that clip was used to build the fix, so it is not a test result.

The fix only helps the cameras agree on which ball is which. Positions in metres still use the original calibration, so a badly calibrated camera still gives wrong distances.

Not measured on this footage: passes, shots, goals, player positions and whether each player keeps the same identity. The code made 27 player tracks in clip 2 and 24 in clip 3, so some players were probably split. The 3D reference uses the same camera calibration as the code, so these distances leave out calibration error.

![The same moment drawn from both cameras, with the ball path and players](docs/real-cameras.png)

*Clip 3 as each camera sees it, drawn from the code's results. The player positions have not been checked against a reference.*

To repeat the test and draw these pictures, see [`benchmarks/issia.py`](benchmarks/issia.py). The footage is for non-commercial research only, so no video frames are included or shown here.

Sources: T. D'Orazio, M. Leo, N. Mosca, P. Spagnolo and P. L. Mazzeo, "A Semi-Automatic System for Ground Truth Generation of Soccer Video Sequences", AVSS 2009. Camera calibration, 3D ball positions and the football ball detector come from [SoccerNet-v3D](https://github.com/mguti97/SoccerNet-v3D) by Gutiérrez-Pérez and Agudo, 2025.

## Results on a real handball match, one camera

A handball court is the same size as a futsal court, and this match has labelled player positions, so it tests the one-camera mode and the player tracking. I set the camera up on one clip, locked the code, then ran and scored a second clip once.

| 30 seconds, 301 frames | Unseen clip |
|---|---|
| Labelled players placed within 2 m | **73%** |
| Labelled players placed within 1 m | 67% |
| Typical distance from the label, for those placed | 0.45 m |
| 95% of those within | 1.11 m |
| Tracked people who match no labelled player | 2.0 a frame |
| Identity switches | 32 |
| Ball | **not tracked** |

- **Players:** YOLO boxed 65% of the labelled players, and the tracking filled some of the gaps. They are small in this very wide picture.
- **Identity:** 32 switches in 30 seconds is too many to trust one player's distance or speed over a whole match.
- **Ball:** it is about 8 pixels wide and often in a hand. YOLO saw it in 3% of frames, and the tracked ball was never within 30 pixels of the real one. Passes and shots need the ball, so they were not tested.
- **Distances:** I calibrated from the lines painted on the floor. The labels use the dataset's own calibration, so the error includes the difference between the two.

To repeat it, see [`benchmarks/handball.py`](benchmarks/handball.py).

Source: A. Scott and others, "TeamTrack: A Dataset for Multi-Sport Multi-Object Tracking in Full-pitch Videos", 2024. [Code](https://github.com/AtomScott/TeamTrack) and [data](https://www.kaggle.com/datasets/atomscott/teamtrack), MIT licence, copyright 2023 Atom Scott.

## Use your own footage

Put `left.mp4` and `right.mp4` in a folder. Both need the same frame rate. Copy `match.config.example.json` there as `match.config.json`, then:

```
pip install -r requirements-video.txt
python -m futsal annotate my-match
python -m futsal detect my-match
python -m futsal analyse my-match
python -m futsal review my-match
```

- With one camera, use only `left.mp4`. Players and passes along the floor still work, but height cannot be measured, so a ball in the air is placed too far from the camera.
- `skip` in the config drops frames from the start of a video, so both begin at the same moment.
- `number model` is an optional YOLO classifier whose class names are shirt numbers. Without one, players have no numbers and are easier to mix up.
- `python -m futsal inspect my-match` opens the 3D positions in Rerun, for debugging.

## Limits

- Tested on about 17 seconds of one real football match and 30 seconds of one real handball match, and no real futsal.
- With one very wide camera, small players are missed, identities get mixed up and the ball is not found.
- A defender standing next to the ball can be counted as a turnover.
- Teams are assumed to keep the same end. Analyse each half separately.
- A goalkeeper in a different colour may end up with no team.
- Lens distortion is not corrected, and distances are only as good as the camera calibration.

## Tests

```
python -m pytest
```
