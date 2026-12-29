"""Command line: demo, calibrate, measure."""
import argparse
import os
import sys

from .camera import Calibration, Clip, MeasureError, draw_track, measure
from .flight import CLUBS, air_density, carry
from .launch import MPH, YARD


def click_two_points(grey):
    import cv2
    h, w = grey.shape
    scale = min(1.0, 1400 / w)
    view = cv2.cvtColor(cv2.resize(grey, None, fx=scale, fy=scale), cv2.COLOR_GRAY2BGR)
    points = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x / scale, y / scale))
            cv2.drawMarker(view, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 16, 1)

    title = "Click both ends of the stick, then press any key (Esc cancels)"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        cv2.imshow(title, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            raise MeasureError("Calibration cancelled.")
        if key != 255 and len(points) == 2:
            break
    cv2.destroyAllWindows()
    return points


def show(launch, club, rho, offline=None):
    c = carry(launch, club, rho)
    print(f"Ball speed    {launch.ball_speed / MPH:6.1f} mph")
    print(f"Launch angle  {launch.launch_angle:6.1f} deg")
    print(f"Carry         {c.yards:6.0f} yd   (no wind)")
    if not c.spin_measured:
        print(f"              {c.low / YARD:.0f} to {c.high / YARD:.0f} yd if spin is up to 25% off the "
              f"assumed {c.spin_rpm:.0f} rpm")
    if offline is not None:
        print(f"Offline       {abs(offline):6.1f} deg {'away from' if offline >= 0 else 'toward'} the camera (rough)")
    for w in launch.warnings:
        print("Warning:", w)


def run(clip, cal, args, picture):
    track = measure(clip, cal, args.readout_ms)
    show(track.launch, args.club, air_density(args.temp_c, args.altitude_m), track.offline_deg)
    draw_track(clip, track, picture)
    print(f"Used {len(track.points_px)} frames. Check the circles are on the ball: {picture}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="launchmonitor", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    flight = argparse.ArgumentParser(add_help=False)
    flight.add_argument("--club", choices=CLUBS, help="improves the spin guess used for carry")
    flight.add_argument("--temp-c", type=float, default=20)
    flight.add_argument("--altitude-m", type=float, default=0)
    flight.add_argument("--readout-ms", type=float, default=0, help="rolling shutter time, see README")

    d = sub.add_parser("demo", parents=[flight], help="make a fake clip and measure it")
    d.add_argument("--speed-mph", type=float, default=120)
    d.add_argument("--angle", type=float, default=16)
    d.add_argument("--out", default="demo.mp4")

    c = sub.add_parser("calibrate", help="set the scale from a stick of known length")
    c.add_argument("clip")
    c.add_argument("--length-in", type=float, required=True, help="stick length in inches")
    c.add_argument("--distance-ft", type=float, required=True, help="camera to the ball's line, in feet")
    c.add_argument("--points", help="x1,y1,x2,y2 in pixels, instead of clicking")

    m = sub.add_parser("measure", parents=[flight], help="measure one shot")
    m.add_argument("clip")
    m.add_argument("--fps", type=float, help="speed it was filmed at, if the file has been retimed")
    for s in (c, m):
        s.add_argument("--cal", default="calibration.json")
    args = p.parse_args(argv)

    try:
        if args.cmd == "demo":
            from .simulate import simulate, write_video
            frames, cal = simulate(args.speed_mph * MPH, args.angle, 3000, offline_deg=2)
            write_video(frames, args.out)
            print(f"Made {args.out}: {args.speed_mph:g} mph at {args.angle:g} deg, 2 deg offline. Measured:")
            run(Clip(args.out), cal, args, os.path.splitext(args.out)[0] + "_track.png")
        elif args.cmd == "calibrate":
            grey = next(Clip(args.clip).frames())[2]
            if args.points:
                v = [float(n) for n in args.points.split(",")]
                if len(v) != 4:
                    p.error("--points needs four numbers: x1,y1,x2,y2")
                pts = [v[:2], v[2:]]
            else:
                pts = click_two_points(grey)
            h, w = grey.shape
            cal = Calibration.from_points(*pts, args.length_in * 25.4, w, h, args.distance_ft * 0.3048)
            cal.save(args.cal)
            print(f"Saved {args.cal}: frame is {w * cal.mm_per_px / 1000:.2f} m wide, a ball is "
                  f"{cal.ball_px:.0f} pixels, tilt {cal.level_deg:+.1f} deg")
            if cal.ball_px < 12:
                print("Warning: the ball is very small in the picture. Move the camera closer.")
        else:
            run(Clip(args.clip, args.fps), Calibration.load(args.cal), args,
                os.path.splitext(args.clip)[0] + "_track.png")
    except MeasureError as e:
        sys.exit(f"Could not measure: {e}")
    except FileNotFoundError as e:
        sys.exit(f"File not found: {e.filename}. Run calibrate first if this is the calibration file.")


if __name__ == "__main__":
    main()
