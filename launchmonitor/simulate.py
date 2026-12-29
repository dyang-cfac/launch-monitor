"""Makes fake slow-motion clips of shots with known speed and angle, for testing."""
import math

import cv2
import numpy as np

from .camera import Calibration
from .flight import AERO, AREA, G, MASS, RADIUS

W, H = 1920, 1080


def simulate(ball_speed, launch_deg, spin_rpm=3000, *, fps=240, exposure=1 / 2000, distance=3.0,
             width_m=3.5, offline_deg=0.0, roll_deg=0.0, readout_ms=0.0, left_handed=False,
             noise=3.0, distortion=0.0, ball_shade=240, seed=0,
             before=16, after=30):
    """Return (frames, calibration). The camera faces the ball's line, `distance` metres away."""
    rng = np.random.default_rng(seed)
    f = W / width_m * distance                                    # focal length in pixels
    side = -1 if left_handed else 1
    tee = np.array([-side * width_m * 0.36, -width_m * H / W * 0.32, 0.0])
    ground = tee[1] - RADIUS - 0.02
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))

    def project(p):
        """World metres (x right, y up, z away from camera) to pixels."""
        x, y = p[0] * f / (distance + p[2]), p[1] * f / (distance + p[2])
        d = 1 + distortion * (x * x + y * y) / (W / 2) ** 2        # lens bend, at the frame edge
        return W / 2 + d * (cr * x - sr * y), H / 2 - d * (sr * x + cr * y)

    # Fine-grained true flight, including drag, lift and gravity
    la, off = math.radians(launch_deg), math.radians(offline_deg)
    v = ball_speed * np.array([side * math.cos(la) * math.cos(off), math.sin(la), math.cos(la) * math.sin(off)])
    step, pos = 1e-4, tee.copy()
    path = [pos.copy()]
    s0 = spin_rpm * 2 * math.pi / 60 * RADIUS
    for _ in range(int((after + 2) / fps / step)):
        sp = np.linalg.norm(v)
        s, k = s0 / sp, 0.5 * 1.204 * AREA / MASS
        horiz = np.hypot(v[0], v[2])
        lift = np.array([-v[0] * v[1] / horiz, horiz, -v[2] * v[1] / horiz]) / sp
        v = v + step * (k * sp ** 2 * (AERO[2] * s ** AERO[3] * lift - (AERO[0] + AERO[1] * s) * v / sp) - [0, G, 0])
        pos = pos + v * step
        path.append(pos.copy())
    path = np.array(path)

    def ball_at(t):
        return tee if t <= 0 else path[min(int(round(t / step)), len(path) - 1)]

    # Background: sky, a rough tree line, mown grass, a white stick and a spare ball
    yy, xx = np.mgrid[0:H, 0:W]
    horizon = H * 0.45 + 12 * np.sin(xx / 60) + 8 * np.sin(xx / 17)
    texture = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2)
    texture /= texture.std()
    base = np.where(yy < horizon, 165 - 25 * yy / H, 88 + 12 * texture)
    base = np.where((yy < horizon) & (yy > horizon - 130), 60 + 10 * texture, base).astype(np.float32)
    a, b = np.array([-0.6, ground, 0]), np.array([0.6, ground, 0])
    cv2.line(base, *[tuple(int(round(c)) for c in project(p)) for p in (a, b)], 225, 4, cv2.LINE_AA)
    cal = Calibration.from_points(project(a), project(b), 1200, W, H, distance)
    sx, sy = project([side * 0.9, ground - 0.15, -0.3])
    cv2.circle(base, (int(sx), int(sy)), int(RADIUS * f / (distance - .3)), 235, -1, cv2.LINE_AA)

    def paint(img, centres, radii, shade):
        """Draw a disc smeared over the exposure."""
        cs = np.array(centres)
        m = max(radii) + 3
        x0, y0 = np.floor(cs.min(0) - m).astype(int)
        x1, y1 = np.ceil(cs.max(0) + m).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x0 >= x1 or y0 >= y1:
            return
        gy, gx = np.mgrid[y0:y1, x0:x1]
        cover = np.zeros(gx.shape, np.float32)
        for (cx, cy), r in zip(cs, radii):
            cover += np.clip(r + 0.5 - np.hypot(gx - cx, gy - cy), 0, 1)
        cover /= len(cs)
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - cover) + shade * cover

    grain = rng.normal(0, noise, (H + 64, W + 64)).astype(np.float32)
    hit = before + rng.uniform(0.05, 0.95)                         # impact falls between frames
    frames = []
    for i in range(before + after):
        img = base.copy()
        start = (i - hit) / fps
        # Golfer: a dark body that sways a little, behind the ball line
        gx, gy = project([tee[0] + side * 0.02 * math.sin(i / 9), ground + 0.85, 0.8])
        cv2.ellipse(img, (int(gx), int(gy)), (95, 330), roll_deg, 0, 360, 45, -1, cv2.LINE_AA)
        # Rolling shutter: a row is exposed later the further down it is
        def when(x_of_t):
            t = start
            for _ in range(3):
                t = start + readout_ms / 1000 * project(x_of_t(t))[1] / H
            return t
        head_speed = ball_speed / 1.42
        def club(t):
            u = t * head_speed * (0.72 if t > 0 else 1)
            return np.array([tee[0] - side * 0.045 + side * u, tee[1] + min(0.9 * u * u, 2.5), 0.02])
        t = when(club)
        pts = [project(club(t + e)) for e in np.linspace(0, exposure, 7)]
        if -0.05 < t < 0.05:
            paint(img, pts, [0.045 * f / distance] * 7, 150)
            hx, hy = project([tee[0], ground + 1.0, 0.4])
            cv2.line(img, tuple(int(c) for c in pts[3]), (int(hx), int(hy)), 110, 4, cv2.LINE_AA)
        t = when(ball_at)
        world = [ball_at(t + e) for e in np.linspace(0, exposure, 15)]
        paint(img, [project(p) for p in world], [RADIUS * f / (distance + p[2]) for p in world], ball_shade)
        gy, gx = rng.integers(0, 64, 2)
        img = cv2.GaussianBlur(img, (3, 3), 0) + grain[gy:gy + H, gx:gx + W]
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    return frames, cal


def write_video(frames, path, fps=240):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not out.isOpened():
        raise RuntimeError("This OpenCV install cannot write mp4 video.")
    for g in frames:
        out.write(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    out.release()
