"""The one thing every sensor must produce.

A camera, a radar or anything else only has to return a `Launch`. Nothing
downstream (carry model, display) knows which sensor it came from.
"""
from dataclasses import dataclass, field

MPH = 0.44704        # metres per second in 1 mph
YARD = 0.9144        # metres in 1 yard


@dataclass
class Launch:
    ball_speed: float                 # m/s, just after impact
    launch_angle: float               # degrees above horizontal
    spin_rpm: float | None = None     # None when the sensor cannot measure it
    warnings: list[str] = field(default_factory=list)
