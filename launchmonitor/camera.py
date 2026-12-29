"""Camera sensor: turns a side-on, high-frame-rate clip of one shot into a Launch.

Steps: find the ball sitting still, find the frame where it leaves, pick out
moving ball-sized blobs in the next frames, keep the ones that lie on a single
straight path starting at the tee, then fit a 3D launch to them.

Why 3D from one camera: a ball hit away from the camera looks slower and slower
as it recedes. That curve in its timing reveals how far offline it went, and
ignoring it would misread speed by about 7% on a shot 5 degrees offline.
"""
from dataclasses import asdict, dataclass
import json
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from .flight import G, drag_and_lift, typical_spin
from .launch import Launch

BALL_MM = 42.67
MIN_FPS = 100
MAX_SMEAR = 6.0         # reject a ball streak longer than this many ball widths
WARN_SMEAR = 3.5
FRAMES_AFTER = 40       # how far past impact to look for the ball


class MeasureError(Exception):
    """The clip could not be measured; the message says why and what to change."""


@dataclass
class Calibration:
    mm_per_px: float
    level_deg: float      # tilt of the ground reference in the image, + = right end higher
    width: int
    height: int
    distance_m: float     # camera to the ball's line

    @classmethod
    def from_points(cls, p1, p2, length_mm, width, height, distance_m):
        """Two ends of an object of known length lying level along the target line."""
        (x1, y1), (x2, y2) = sorted([p1, p2])
        px = math.hypot(x2 - x1, y2 - y1)
        if px < 50:
            raise MeasureError("The two calibration points are too close together.")
        return cls(length_mm / px, math.degrees(math.atan2(y1 - y2, x2 - x1)), width, height, distance_m)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))

    @property
    def ball_px(self):
        return BALL_MM / self.mm_per_px

    def to_metres(self, pts):
        """Pixels to metres from the image centre, x right and y up, camera tilt removed."""
        pts = (np.asarray(pts, float) - [self.width / 2, self.height / 2]) * [1, -1] * self.mm_per_px / 1000
        return pts @ self._turn()

    def to_pixels(self, metres):
        """The reverse of to_metres."""
        pts = np.asarray(metres, float) @ self._turn().T
        return pts * 1000 / self.mm_per_px * [1, -1] + [self.width / 2, self.height / 2]

    def _turn(self):
        a = -math.radians(self.level_deg)
        return np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


class Clip:
    """Video file read as grey frames with a timestamp for each one."""

    def __init__(self, path, fps=None):
        self.path, self.fps = str(path), fps

    def frames(self, start=0, stop=None):
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise MeasureError(f"Could not open {self.path}")
        try:
            i = 0
            while stop is None or i < stop:
                if not cap.grab():
                    return
                if i >= start:
                    t = i / self.fps if self.fps else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    ok, img = cap.retrieve()
                    if not ok:
                        return
                    yield i, t, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                i += 1
        finally:
            cap.release()


@dataclass
class Track:
    launch: Launch
    tee_px: tuple
    points_px: list         # ball centre in each frame used
    impact_frame: int
    frames_used: list
    fit_error_mm: float
    offline_deg: float      # + = away from the camera; rough
    smear: float            # ball streak length, in ball widths (1 = sharp)


def find_resting_balls(grey, ball_px):
    """Bright round spots of about the right size, as (x, y, diameter)."""
    r = max(3, int(round(ball_px * 1.5)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    tophat = cv2.morphologyEx(cv2.GaussianBlur(grey, (3, 3), 0), cv2.MORPH_TOPHAT, kernel)
    found = {}
    for thresh in (100, 70, 45, 25):
        _, mask = cv2.threshold(tophat, thresh, 255, cv2.THRESH_BINARY)
        n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        for (x, y, w, h, area), c in zip(stats[1:], centres[1:]):
            d = 2 * math.sqrt(area / math.pi)
            if 0.6 < d / ball_px < 1.4 and 0.65 < w / h < 1.55 and area > 0.65 * w * h:
                key = (round(c[0] / ball_px), round(c[1] / ball_px))
                found.setdefault(key, (c[0], c[1], d))
    return list(found.values())


def _departures(clip, balls, ball_px):
    """Yield (ball, last frame it was seen) for each resting ball that vanishes."""
    half, slack = int(round(ball_px * 0.8)), max(2, int(round(ball_px * 0.3)))
    refs, seen, count = [], [[] for _ in balls], 0
    for i, _, grey in clip.frames():
        for k, (x, y, _) in enumerate(balls):
            cx, cy = int(round(x)), int(round(y))
            if i == 0:
                refs.append(grey[max(0, cy - half):cy + half + 1, max(0, cx - half):cx + half + 1].copy())
            area = grey[max(0, cy - half - slack):cy + half + slack + 1,
                        max(0, cx - half - slack):cx + half + slack + 1]
            seen[k].append(cv2.matchTemplate(area, refs[k], cv2.TM_CCOEFF_NORMED).max() > 0.6)
        count += 1
    out = []
    for ball, s in zip(balls, seen):
        for i in range(count - 1):
            if s[i] and not any(s[i + 1:i + 16]):
                out.append((i, ball))
    return sorted(out, key=lambda e: e[0])


def _median(images):
    """Per-pixel median of 2 to 4 images: drop the darkest and brightest, average the rest."""
    if len(images) == 2:
        return cv2.addWeighted(images[0], 0.5, images[1], 0.5, 0)
    lo = hi = images[0]
    total = np.zeros(lo.shape, np.uint16)
    for g in images:
        lo, hi = cv2.min(lo, g), cv2.max(hi, g)
        total += g
    return ((total - lo - hi) // (len(images) - 2)).astype(np.uint8)


def _moving_blobs(frames, k, ball_px):
    """Centres of ball-sized things in frame k that were not there just before or after."""
    others = [frames[j] for j in (k - 3, k - 2, k + 2, k + 3) if 0 <= j < len(frames)]
    background = _median(others)
    diff = cv2.GaussianBlur(cv2.absdiff(frames[k], background), (3, 3), 0)
    n = max(3, int(ball_px * 0.4) | 1)
    joiner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    found = []
    for thresh in (14, 28, 50):
        _, mask = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, joiner)      # a faint streak can break up
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for m in range(1, n):
            x, y, w, h, area = stats[m]
            if not 0.3 * ball_px ** 2 < area < 14 * ball_px ** 2 or max(w, h) > 13 * ball_px:
                continue
            if x == 0 or y == 0 or x + w == diff.shape[1] or y + h == diff.shape[0]:
                continue                                    # cut off by the frame edge
            ys, xs = np.nonzero(labels[y:y + h, x:x + w] == m)
            narrow, wide = np.maximum(np.linalg.eigvalsh(np.cov(xs, ys)), 0)
            width, length = 4 * math.sqrt(narrow), math.sqrt(12 * wide)
            if not 0.5 < width / ball_px < 1.6:
                continue
            weight = diff[y + ys, x + xs].astype(float)
            found.append((x + np.average(xs, weights=weight), y + np.average(ys, weights=weight), length))
    return found


def _find_path(obs, tee, t_impact, dt):
    """Best straight path among blobs. obs rows: frame, time, x, y (metres), px x, px y."""
    ball = BALL_MM / 1000
    frame, t, p = obs[:, 0], obs[:, 1] - t_impact, obs[:, 2:4].copy()
    p[:, 1] += 0.5 * G * t ** 2                             # take gravity out
    best = None
    for a in range(len(obs)):
        for b in range(len(obs)):
            if not 1 <= frame[b] - frame[a] <= 6:
                continue
            v = (p[b] - p[a]) / (t[b] - t[a])
            speed = np.hypot(*v)
            if not 5 < speed < 100 or not -8 < math.degrees(math.atan2(v[1], abs(v[0]))) < 65:
                continue
            t0 = t[a] - (p[a] - tee) @ v / speed ** 2       # when it was nearest the tee
            miss = np.linalg.norm(p[a] + v * (t0 - t[a]) - tee)
            if not -0.75 * dt < t0 < 1.75 * dt or miss > 1.5 * ball:
                continue
            err = np.linalg.norm(p[a] + v * (t - t[a])[:, None] - p, axis=1)
            keep = []
            for f in np.unique(frame):                      # at most one blob per frame
                idx = np.flatnonzero(frame == f)
                j = idx[np.argmin(err[idx])]
                if err[j] < 0.5 * ball:
                    keep.append(j)
            score = (len(keep), -err[keep].mean())
            if best is None or score > best[0]:
                best = (score, keep)
    if best is None or len(best[1]) < 3:
        return None
    return np.array(best[1])


def _predict(q, t, side, distance):
    """Where the camera sees the ball at times t, for launch q.

    q: impact time (ms), tee x and y (mm), speed (m/s), launch and offline angles (deg).
    """
    t0, x0, y0, speed, la, off = q[0] / 1000, q[1] / 1000, q[2] / 1000, q[3], *np.radians(q[4:6])
    way = np.array([side * math.cos(la) * math.cos(off), math.sin(la), math.cos(la) * math.sin(off)])
    up = np.array([-side * math.sin(la) * math.cos(off), math.cos(la), -math.sin(la) * math.sin(off)])
    drag, lift = drag_and_lift(speed, typical_spin(speed, q[4]))
    acc = lift * up - drag * way - np.array([0, G, 0])
    s = np.maximum(t - t0, 0)[:, None]
    pos = np.array([x0, y0, 0]) + speed * way * s + 0.5 * acc * s ** 2
    return pos[:, :2] * (distance / (distance + pos[:, 2]))[:, None]


def _fit_launch(obs, keep, tee, t_impact, distance):
    """Refine the straight path into a 3D launch, picking up blobs it missed."""
    t, p = obs[:, 1] - t_impact, obs[:, 2:4]
    a, b = keep[0], keep[-1]
    v = (p[b] - p[a]) / (t[b] - t[a])
    side = 1 if v[0] > 0 else -1
    q = np.array([0, tee[0] * 1000, tee[1] * 1000, np.hypot(*v), math.degrees(math.atan2(v[1], abs(v[0]))), 0])
    start = q.copy()

    def cost(q):
        seen = (_predict(q, t[keep], side, distance) - p[keep]).ravel() * 1000 / 3     # 3 mm noise
        # Loose expectations: tee within 5 mm, shot within about 8 degrees of straight
        return np.concatenate([seen, (q[1:3] - start[1:3]) / 5, [q[5] / 8]])

    lower, upper = [-20, -np.inf, -np.inf, 4, -15, -30], [20, np.inf, np.inf, 110, 75, 30]
    for reach in (0.04, 0.015, 0.015, 0.015):
        q = least_squares(cost, q, bounds=(lower, upper), loss="soft_l1", x_scale=[1, 5, 5, 5, 1, 5]).x
        err = np.linalg.norm(_predict(q, t, side, distance) - p, axis=1)
        new = []
        for f in np.unique(obs[:, 0]):
            idx = np.flatnonzero(obs[:, 0] == f)
            j = idx[np.argmin(err[idx])]
            if err[j] < reach and t[j] > q[0] / 1000:
                new.append(j)
        if len(new) < 3:
            break
        keep = np.array(new)
    return keep, q, err[keep]


def _frames_in_view(q, times, side, cal, tee_px, smear):
    """How many frames should show the ball whole and clear of the tee, going by the fit."""
    px = cal.to_pixels(_predict(q, times, side, cal.distance_m))
    edge = (smear / 2 + 1) * cal.ball_px
    inside = np.all((px > edge) & (px < np.array([cal.width, cal.height]) - edge), axis=1)
    clear = np.linalg.norm(px - tee_px, axis=1) > 2.5 * cal.ball_px
    return int(np.sum(inside & clear & (times > q[0] / 1000)))


def measure(clip: Clip, cal: Calibration, readout_ms=0.0) -> Track:
    """readout_ms: time the sensor takes to read top row to bottom row (rolling shutter)."""
    first = [(t, g) for _, t, g in clip.frames(stop=12)]
    if len(first) < 12:
        raise MeasureError("The clip is too short.")
    dt = float(np.median(np.diff([t for t, _ in first])))
    if dt <= 0 or 1 / dt < MIN_FPS:
        fps = f"{1 / dt:.0f}" if dt > 0 else "unknown"
        raise MeasureError(
            f"This file plays at {fps} frames per second, which is too slow or has been retimed. "
            "Export the original slow-motion file, or pass --fps with the speed it was filmed at.")
    h, w = first[0][1].shape
    if (w, h) != (cal.width, cal.height):
        raise MeasureError(f"The clip is {w}x{h} but calibration was {cal.width}x{cal.height}. Calibrate again.")

    balls = find_resting_balls(first[0][1], cal.ball_px)
    if not balls:
        raise MeasureError("No resting ball found in the first frame. Check the calibration, "
                           "and that the ball is in view and brighter than the ground.")
    departures = _departures(clip, balls, cal.ball_px)
    best = None
    for impact, ball in departures:
        start = max(0, impact - 3)
        got = list(clip.frames(start, impact + FRAMES_AFTER))
        frames = [g for _, _, g in got]
        t_impact = got[impact - start][1] + readout_ms / 1000 * ball[1] / h
        obs = []
        for k in range(impact - start + 1, len(got)):
            for x, y, length in _moving_blobs(frames, k, cal.ball_px):
                if math.hypot(x - ball[0], y - ball[1]) < 2.5 * cal.ball_px:
                    continue                    # still touching the club head, so not trustworthy
                mx, my = cal.to_metres([x, y])
                obs.append((got[k][0], got[k][1] + readout_ms / 1000 * y / h, mx, my, x, y, length))
        if len(obs) < 3 or len(obs) > 1500:
            continue
        obs = np.array(obs)
        tee = cal.to_metres(ball[:2])
        keep = _find_path(obs, tee, t_impact, dt)
        if keep is None:
            continue
        fit = _fit_launch(obs, keep, tee, t_impact, cal.distance_m)
        if best is None or len(fit[0]) > len(best[0][0]):
            best = (fit, obs, impact, ball, np.array([t for _, t, _ in got[impact - start + 1:]]) - t_impact)
    if best is None:
        raise MeasureError(
            f"Found {len(balls)} possible ball(s) at rest but no clean ball flight. "
            "The ball needs to be visible for at least 3 frames after impact, and not badly blurred: "
            "use a shutter of 1/1000 s or faster.")

    (keep, q, err), obs, impact, ball, times = best
    speed, angle, offline = (float(c) for c in q[3:6])
    smear = float(np.median(obs[keep, 6])) / cal.ball_px
    if smear > MAX_SMEAR:
        raise MeasureError(
            f"The ball is too blurry: it smears to {smear:.0f} times its width in each frame. "
            f"The shutter was about 1/{speed / (smear * BALL_MM / 1000):.0f} s; use 1/1000 s or faster, "
            "or film in brighter light.")

    side = 1 if obs[keep[-1], 2] > obs[keep[0], 2] else -1
    expected = _frames_in_view(q, times, side, cal, ball[:2], smear)
    if len(keep) <= 6 and len(keep) < 0.7 * expected:
        raise MeasureError(
            f"The ball was only clear in {len(keep)} of the {expected} frames it should be in, so the numbers "
            "can't be trusted. It is probably too blurry or blends into the background: use a shutter of "
            "1/1000 s or faster, brighter light, or a darker background.")

    warnings = []
    if smear > WARN_SMEAR:
        warnings.append(f"The ball is blurry ({smear:.0f} times its width in each frame), so expect more error. "
                        "Use a faster shutter, 1/1000 s or better.")
    if len(keep) < 5:
        warnings.append(f"Only {len(keep)} frames had a usable ball, so expect more error. "
                        "Move the camera back or put the ball nearer the edge of the frame.")
    if abs(ball[2] / cal.ball_px - 1) > 0.2:
        warnings.append("The ball looks the wrong size for this calibration. Check the reference "
                        "length and that it lay on the ball's line.")
    fit_mm = float(np.sqrt((err ** 2).mean()) * 1000)
    if abs(offline) > 12:
        warnings.append("The shot looks far offline, or the camera is not square to the target line. "
                        "Expect more speed error.")
    if fit_mm > 6:
        warnings.append(f"The ball positions are scattered ({fit_mm:.0f} mm). Check the picture.")
    return Track(Launch(speed, angle, None, warnings), ball[:2],
                 [tuple(q) for q in obs[keep, 4:6]], impact, [int(f) for f in obs[keep, 0]], fit_mm, offline, smear)


def draw_track(clip: Clip, track: Track, path):
    """Save one picture with every tracked ball position, to check by eye."""
    last = track.frames_used[-1]
    images = [g for _, _, g in clip.frames(track.impact_frame, last + 1)]
    img = cv2.cvtColor(np.max(np.stack(images), axis=0), cv2.COLOR_GRAY2BGR)
    cv2.drawMarker(img, tuple(int(round(c)) for c in track.tee_px), (0, 200, 255), cv2.MARKER_CROSS, 30, 2)
    for p in track.points_px:
        cv2.circle(img, tuple(int(round(c)) for c in p), 22, (0, 0, 255), 2)
    cv2.imwrite(str(path), img)
