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

Ten one-minute matches, none of them used while writing the code:

| | Found | Wrong |
|---|---|---|
| Ball position | 99.4% of frames in play | typical error 3 to 4 cm |
| Player position | 11 people, 11 tracks in 9 of 10 matches | typical error 3 to 5 cm |
| Passes | 132 of 151 | 8 |
| Turnovers | 36 of 40 | 23 |
| Shots | 23 of 24 | 4 |
| Goals | 10 of 11 | 0 |

The simulated ball detectors are set to miss often: the first one sees the ball in about 61% of frames. The simulation also adds false alarms, hidden players and misread shirt numbers.

**These numbers show that the method works, not how it would do on real footage.** Real matches bring motion blur, crowded play, lens distortion and shadows.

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

- The `detect` step is tested with a stand-in model, not on real match video.
- A defender standing next to the ball can be counted as a turnover.
- Teams are assumed to keep the same end. Analyse each half separately.
- A goalkeeper in a different colour may end up with no team.
- Strong lens distortion is not corrected.

## Tests

```
python -m pytest
```
