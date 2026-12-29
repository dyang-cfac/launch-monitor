import numpy as np
import pytest

from launchmonitor.flight import CLUBS, air_density, carry, fly, typical_spin
from launchmonitor.launch import MPH, YARD, Launch
from launchmonitor.tour_data import LPGA, PGA


def test_no_air_matches_textbook_range():
    f = fly(50, 30, 0, rho=0, dt=0.001)
    assert f.carry == pytest.approx(50 ** 2 * np.sin(np.radians(60)) / 9.81, rel=1e-3)


def test_carry_close_to_tour_averages():
    err = [fly(v * MPH, a, s).carry / YARD - c for _, v, a, s, _, _, c in PGA + LPGA]
    assert np.mean(np.abs(err)) < 4 and np.max(np.abs(err)) < 13


def test_thin_air_flies_further():
    assert air_density(20, 0) == pytest.approx(1.204, abs=0.002)
    assert fly(70, 12, 2600, air_density(20, 1600)).carry > fly(70, 12, 2600).carry


def test_ball_hit_into_the_ground_has_no_carry():
    assert fly(40, -2, 3000).carry == 0


@pytest.mark.parametrize("club", CLUBS + [None])
def test_spin_guess_is_sane(club):
    for mph in (40, 90, 140, 180):
        assert 1500 < typical_spin(mph * MPH, 15, club) < 11000


def test_measured_spin_is_used_when_a_sensor_has_it():
    c = carry(Launch(60, 14, spin_rpm=5000))
    assert c.spin_measured and c.low == c.high == c.metres
    guess = carry(Launch(60, 14))
    assert guess.low < guess.metres <= guess.high
