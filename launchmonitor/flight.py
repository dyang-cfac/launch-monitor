"""Carry distance from launch conditions: gravity, drag and spin lift.

Drag and lift coefficients depend on the spin ratio S = (surface speed) / (ball speed):
    Cd = CD0 + CD1 * S        Cl = CL0 * S ** CL1
The four constants are fitted by tools/fit_flight.py to published tour averages.
"""
from dataclasses import dataclass
import math

from .launch import MPH, YARD, Launch
from .tour_data import LPGA, PGA

G = 9.81
MASS = 0.04593                      # kg, the rules-of-golf maximum
RADIUS = 0.02135                    # m
AREA = math.pi * RADIUS ** 2
SPIN_DECAY = 0.04                   # fraction of spin lost per second (assumed)
AERO = (0.2253, 0.303, 0.4471, 0.3646)   # CD0, CD1, CL0, CL1


def air_density(temp_c=20.0, altitude_m=0.0):
    pressure = 101325 * (1 - 2.25577e-5 * altitude_m) ** 5.25588
    return pressure / (287.05 * (temp_c + 273.15))


@dataclass
class Flight:
    carry: float          # m
    height: float         # m
    land_angle: float     # degrees
    time: float           # s


def drag_and_lift(speed, spin_rpm, rho=1.204, aero=AERO):
    """Accelerations in m/s^2: drag against the motion, lift at right angles to it."""
    s = spin_rpm * 2 * math.pi / 60 * RADIUS / speed
    q = 0.5 * rho * AREA * speed ** 2 / MASS
    return q * (aero[0] + aero[1] * s), q * aero[2] * s ** aero[3]


def fly(ball_speed, launch_deg, spin_rpm, rho=1.204, aero=AERO, dt=0.01):
    """Integrate the flight back down to launch height. No wind, straight shot."""
    cd0, cd1, cl0, cl1 = aero
    omega0 = spin_rpm * 2 * math.pi / 60
    k = 0.5 * rho * AREA / MASS

    def accel(vx, vy, t):
        v = math.hypot(vx, vy)
        s = omega0 * math.exp(-SPIN_DECAY * t) * RADIUS / v
        cd, cl = cd0 + cd1 * s, cl0 * s ** cl1 if s > 0 else 0.0
        return -k * v * (cd * vx + cl * vy), -G + k * v * (cl * vx - cd * vy)

    a = math.radians(launch_deg)
    x = y = t = top = 0.0
    vx, vy = ball_speed * math.cos(a), ball_speed * math.sin(a)
    if vy <= 0:
        return Flight(0.0, 0.0, -launch_deg, 0.0)
    while True:
        ax, ay = accel(vx, vy, t)
        mx, my = vx + ax * dt / 2, vy + ay * dt / 2          # midpoint step
        ax, ay = accel(mx, my, t + dt / 2)
        nx, ny = x + mx * dt, y + my * dt
        if ny <= 0 and my < 0:
            f = y / (y - ny)
            return Flight(x + f * (nx - x), top, math.degrees(math.atan2(-my, mx)), t + f * dt)
        x, y, vx, vy, t = nx, ny, vx + ax * dt, vy + ay * dt, t + dt
        top = max(top, y)


CLUBS = [row[0] for row in PGA]


def typical_spin(ball_speed, launch_deg, club=None):
    """Guess spin when it was not measured.

    With a club: the tour spin for that club, scaled for ball speed between and
    beyond the men's and women's averages. Without one: the average of the
    tour rows most like this shot.
    """
    mph = ball_speed / MPH
    if club:
        men = next(r for r in PGA if r[0] == club)
        women = next((r for r in LPGA if r[0] == club), men)
        if women is men:
            return float(men[3])
        f = (mph - women[1]) / (men[1] - women[1])
        return women[3] + min(max(f, -0.5), 1.2) * (men[3] - women[3])
    weights = [(1 / (0.05 + ((mph - r[1]) / 12) ** 2 + ((launch_deg - r[2]) / 3) ** 2) ** 2, r[3])
               for r in PGA + LPGA]
    return sum(w * s for w, s in weights) / sum(w for w, _ in weights)


@dataclass
class Carry:
    metres: float
    low: float
    high: float
    spin_rpm: float
    spin_measured: bool

    @property
    def yards(self):
        return self.metres / YARD


def carry(launch: Launch, club=None, rho=1.204, spin_uncertainty=0.25):
    """Carry plus the range it could be if the spin guess is off by 25%."""
    measured = launch.spin_rpm is not None
    spin = launch.spin_rpm if measured else typical_spin(launch.ball_speed, launch.launch_angle, club)
    mid = fly(launch.ball_speed, launch.launch_angle, spin, rho).carry
    others = [mid] if measured else [
        fly(launch.ball_speed, launch.launch_angle, spin * (1 + d), rho).carry
        for d in (-spin_uncertainty, -spin_uncertainty / 2, spin_uncertainty / 2, spin_uncertainty)]
    return Carry(mid, min(others + [mid]), max(others + [mid]), spin, measured)
