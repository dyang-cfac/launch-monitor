import shutil
import subprocess

import pytest

from launchmonitor.__main__ import main
from launchmonitor.camera import Calibration, Clip, MeasureError, measure
from launchmonitor.launch import MPH
from launchmonitor.simulate import simulate, write_video


def shoot(tmp_path, mph, angle, spin=4000, file_fps=None, **kw):
    frames, cal = simulate(mph * MPH, angle, spin, **kw)
    path = tmp_path / "shot.mp4"
    write_video(frames, path, file_fps or kw.get("fps", 240))
    return path, cal


@pytest.mark.parametrize("mph,angle,kw", [
    (165, 11, {}), (100, 22, dict(roll_deg=3)), (45, 30, dict(left_handed=True)),
    (165, 11, dict(offline_deg=-5)), (120, 16, dict(offline_deg=8, fps=120)),
])
def test_recovers_known_shot(tmp_path, mph, angle, kw):
    path, cal = shoot(tmp_path, mph, angle, **kw)
    track = measure(Clip(path), cal)
    assert track.launch.ball_speed / MPH == pytest.approx(mph, rel=0.01)
    assert track.launch.launch_angle == pytest.approx(angle, abs=0.4)
    assert track.offline_deg == pytest.approx(kw.get("offline_deg", 0), abs=1.5)


def test_retimed_file_is_refused_then_works_with_fps(tmp_path):
    path, cal = shoot(tmp_path, 120, 16, file_fps=30)
    with pytest.raises(MeasureError, match="30 frames per second"):
        measure(Clip(path), cal)
    assert measure(Clip(path, fps=240), cal).launch.ball_speed / MPH == pytest.approx(120, rel=0.01)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_uneven_frame_times_are_read_from_the_file(tmp_path):
    """Phones drop frames. Remove one in flight and keep the true timestamps."""
    path, cal = shoot(tmp_path, 120, 16)
    gap = tmp_path / "gap.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "select='not(eq(n,21))'",
                    "-fps_mode", "passthrough", "-c:v", "mpeg4", "-q:v", "3", gap], check=True)
    assert len(list(Clip(gap).frames())) == 45
    assert measure(Clip(gap), cal).launch.ball_speed / MPH == pytest.approx(120, rel=0.01)


def test_moderate_blur_is_measured_with_a_warning(tmp_path):
    path, cal = shoot(tmp_path, 190, 11, exposure=1 / 450)
    track = measure(Clip(path), cal)
    assert track.launch.ball_speed / MPH == pytest.approx(190, rel=0.01)
    assert any("blurry" in w for w in track.launch.warnings)


@pytest.mark.parametrize("mph,kw,message", [
    (190, dict(exposure=1 / 250), "too blurry"),
    (120, dict(exposure=1 / 250, ball_shade=150, noise=6, seed=24), "blurr"),
    (175, dict(exposure=1 / 250, ball_shade=190, noise=6, seed=23), "blurr"),
])
def test_blurry_clip_is_rejected(tmp_path, mph, kw, message):
    path, cal = shoot(tmp_path, mph, 11, 2600, **kw)
    with pytest.raises(MeasureError, match=message):
        measure(Clip(path), cal)


def test_no_shot_gives_a_clear_error(tmp_path):
    frames, cal = simulate(120 * MPH, 16)
    path = tmp_path / "still.mp4"
    write_video(frames[:14] * 3, path)
    with pytest.raises(MeasureError, match="no clean ball flight"):
        measure(Clip(path), cal)


def test_command_line(tmp_path, capsys):
    main(["demo", "--out", str(tmp_path / "d.mp4")])
    out = capsys.readouterr().out
    assert "Carry" in out and (tmp_path / "d_track.png").exists()
    cal = tmp_path / "c.json"
    main(["calibrate", str(tmp_path / "d.mp4"), "--length-in", "48", "--distance-ft", "10",
          "--points", "100,500,800,500", "--cal", str(cal)])
    assert Calibration.load(cal).mm_per_px == pytest.approx(48 * 25.4 / 700)
    with pytest.raises(SystemExit, match="Run calibrate first"):
        main(["measure", str(tmp_path / "d.mp4"), "--cal", str(tmp_path / "missing.json")])
