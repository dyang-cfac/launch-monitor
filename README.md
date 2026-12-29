# launch-monitor
Golf launch monitor project.

Measures **ball speed**, **launch angle** and **carry distance** from a slow-motion phone video filmed side-on.

**Status:** tested only on simulated video. It has not yet seen a real golf shot.

## Try it now, no equipment

Needs Python 3.10 or newer.

```
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m launchmonitor demo --club 7i
```

This makes a fake clip with known numbers, measures it, and saves `demo_track.png` showing what it tracked.

![Tracked ball in the demo clip](examples/demo_track.png)

## Film a real shot

You need a phone that films 240 frames per second (120 works), a tripod, a tape measure, and an alignment stick or anything straight and about 4 ft long.

1. Put the phone on the tripod, landscape, about 10 ft (3 m) from the ball, facing the golfer's chest and square to the target line. Set it level, about 2 ft high. Nobody should stand between the ball and the target.
2. Frame it so the ball sits near one side, with 8 ft or more of clear view on the target side. Use the normal 1x lens, not the ultra-wide.
3. Lay the stick flat along the target line, right by the ball, for the first clip. Measure the stick, and the distance from phone to ball line.
4. Film in bright daylight. A dark background such as trees or a hedge helps, because a white ball fades into bright sky. Lock focus and exposure if the phone allows it. If you can set the shutter, use 1/1000 s or faster.
5. Start recording with the ball already in place. One shot per clip.
6. Copy over the **original** slow-motion file. Shared or edited copies are often converted to 30 frames per second, and the program will refuse those.

```
python -m launchmonitor calibrate shot1.mov --length-in 48 --distance-ft 10
python -m launchmonitor measure shot1.mov --club 7i
```

Click both ends of the stick when the picture opens. Calibrate again whenever the tripod moves. Always look at the saved `_track.png`: the circles should sit on the ball.

## How far to trust it

Simulated accuracy, from `tools/check_accuracy.py` (6 shots per setup, 45 to 165 mph):

| Situation | Speed error (average / worst) | Launch angle error (average / worst) |
|---|---|---|
| Normal, tilted, left-handed, 120 fps, noisy, up to 10° offline | under 0.1% / 0.1% | 0.02° / 0.1° |
| Slow shutter, 1/500 s | 0.1% / 0.4% | 0.02° / 0.1° |
| Lens bends the image 1% | 0.2% / 0.3% | 0.03° / 0.1° |
| Spin 50% away from the guess | 0.1% / 0.2% | 0.1° / 0.2° |
| Rolling shutter of 3 ms, not corrected | 2.1% / 2.5% | 0.03° / 0.1° |

Real clips will be worse than this. The simulator shares its flight physics with the measuring code, and real grass, light and phones are messier. Known limits:

- **Calibration passes straight through.** Measuring the stick 1% wrong makes speed 1% wrong.
- **Blur.** Clips where the ball smears past 6 times its width, or is missing from too many frames, are rejected with a reason. Milder blur gives a warning. In simulation the worst speed error that got through was 2%, with a dull ball at 1/350 s.
- **Rolling shutter.** Phones read the picture row by row. This is the largest simulated error. Once the phone's readout time is known, pass it with `--readout-ms`.
- **Carry uses a guessed spin.** The camera does not measure spin, so spin comes from tour averages for that club. The program prints the range carry could fall in. Amateur spin can differ by more than that range covers.
- **Flight model.** Against 23 Trackman 2023 tour averages it is off by 3.6 yd on average and 12 yd at worst (PGA driver, 12 yd short). The model was fitted to those same numbers. Fitted on one tour and checked on the other, the average error is 3.5 to 6 yd.
- **No wind**, and carry assumes landing at the height the ball was hit from.

## How it is laid out

| File | Job |
|---|---|
| `launchmonitor/launch.py` | The `Launch` result every sensor must return: speed, angle, optional spin |
| `launchmonitor/camera.py` | Camera sensor: video in, `Launch` out |
| `launchmonitor/flight.py` | Carry from a `Launch` |
| `launchmonitor/simulate.py` | Fake clips with known answers |
| `launchmonitor/tour_data.py` | Tour averages used for fitting and the spin guess |
| `tools/` | Accuracy check, flight model fit |

To add a radar or a dedicated camera later, write a module that returns a `Launch`. If it measures spin, carry uses the measured value.

Run the tests with `pip install pytest` and `python -m pytest`.
