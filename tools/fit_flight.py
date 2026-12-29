"""Fit the drag/lift constants to tour averages (needs scipy). Prints values for flight.AERO."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np
from scipy.optimize import least_squares
from launchmonitor.flight import fly
from launchmonitor.launch import MPH, YARD
from launchmonitor.tour_data import PGA, LPGA


def errors(p, rows):
    out = []
    for _, v, la, s, h, land, c in rows:
        f = fly(v * MPH, la, s, aero=p, dt=0.02)
        out.append((f.carry / YARD - c, f.height / YARD - h, f.land_angle - land))
    return np.array(out)


def fit(rows):
    cost = lambda p: (errors(p, rows) / [3, 3, 4]).ravel()
    return least_squares(cost, [0.21, 0.25, 0.5, 0.4], bounds=([.05, 0, .05, .05], [.5, 1.5, 2, 1.5])).x


def report(name, p, rows):
    e = errors(p, rows)
    print(f"{name}: carry mean abs {abs(e[:,0]).mean():.1f} yd, worst {abs(e[:,0]).max():.1f} yd, bias {e[:,0].mean():+.1f}; "
          f"height {abs(e[:,1]).mean():.1f} yd; landing {abs(e[:,2]).mean():.1f} deg")


both = fit(PGA + LPGA)
print("AERO =", tuple(round(float(x), 4) for x in both))
report("fit on all, checked on all", both, PGA + LPGA)
report("fit on PGA, checked on LPGA", fit(PGA), LPGA)
report("fit on LPGA, checked on PGA", fit(LPGA), PGA)
for r, e in zip(PGA + LPGA, errors(both, PGA + LPGA)):
    print(r[0], r[6], np.round(e, 1))
