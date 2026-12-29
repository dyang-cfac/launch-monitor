"""Measure simulated clips over many shots and camera setups, and report the errors."""
import sys, pathlib, tempfile, os
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from launchmonitor.camera import Clip, MeasureError, measure
from launchmonitor.launch import MPH
from launchmonitor.simulate import simulate, write_video

SHOTS = [(165, 11, 2600), (140, 13, 2800), (120, 16, 7000), (100, 22, 8000), (80, 28, 9000), (45, 30, 6000)]
SETUPS = {
    "normal": {}, "camera tilted 3 deg": dict(roll_deg=3), "left-handed": dict(left_handed=True),
    "120 fps": dict(fps=120), "slow shutter 1/500": dict(exposure=1 / 500), "noisy": dict(noise=8),
    "slow shutter 1/250": dict(exposure=1 / 250), "dull ball, 1/500": dict(exposure=1 / 500, ball_shade=160),
    "5 deg offline": dict(offline_deg=5), "5 deg offline, other way": dict(offline_deg=-5),
    "10 deg offline": dict(offline_deg=10), "lens bends image 1%": dict(distortion=-0.01),
    "distance typed 10% wrong, 5 offline": dict(offline_deg=5),
    "half the usual spin": dict(spin=0.5), "1.5x the usual spin": dict(spin=1.5),
    "rolling shutter 3 ms, ignored": dict(readout_ms=3), "rolling shutter 3 ms, corrected": dict(readout_ms=3),
}


def one(job):
    cv2.setNumThreads(1)
    name, (mph, angle, spin), seed = job
    kw = dict(SETUPS[name])
    spin *= kw.pop("spin", 1)
    frames, cal = simulate(mph * MPH, angle, spin, seed=seed, **kw)
    if "typed" in name:
        cal.distance_m *= 1.1
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.mp4")
        write_video(frames, path, kw.get("fps", 240))
        try:
            tr = measure(Clip(path), cal, readout_ms=3 if "corrected" in name else 0)
        except MeasureError as e:
            return name, mph, None, None, str(e)
    return name, mph, 100 * (tr.launch.ball_speed / MPH / mph - 1), tr.launch.launch_angle - angle, len(tr.points_px)


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    jobs = [(n, s, k) for n in SETUPS for s in SHOTS for k in range(seeds)]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, jobs))
    print(f"{'setup':38}{'measured':>9}{'speed err % (mean / worst)':>28}{'angle err deg (mean / worst)':>30}")
    for n in SETUPS:
        rs = [r for r in rows if r[0] == n]
        ok = np.array([(r[2], r[3]) for r in rs if r[2] is not None])
        if len(ok):
            m, w = abs(ok).mean(0), abs(ok).max(0)
            print(f"{n:38}{len(ok):>5}/{len(rs)}{m[0]:>18.2f} / {w[0]:.2f}{m[1]:>20.2f} / {w[1]:.2f}")
        else:
            print(f"{n:38}    0/{len(rs)}")
    for r in rows:
        if r[2] is None or abs(r[2]) > 3 or abs(r[3]) > 1:
            print("  ", r)
