"""Common limits for the planner and independent motion process."""

import math
import struct

FRAME_MAX = 0.24
FB_MAX = 0.16
MAX_SPEED_XY = 1.50  # Norm of measured horizontal velocity, m/s.
XY_WIRE_LIMIT = struct.unpack("f", struct.pack("f", MAX_SPEED_XY))[0]
MAX_ABS_VZ = 0.80  # Measured vertical velocity, m/s. Never a command.
# Accept exactly 0.8 as encoded in the SDK float32 velocity field.
VZ_WIRE_LIMIT = struct.unpack("f", struct.pack("f", MAX_ABS_VZ))[0]
MAX_V = 0.30
BRAKE_SPEEDS = (0.12, 0.20, 0.30, 0.60)
MAX_Y = 0.0
MAX_W = 0.30
MOVING_W = 0.20
NOSE_M = 0.36  # Model half-length. Not a measured distance to the guard.
CLOSE_MIN = 0.86
CLOSE_SPEED = 0.10


def probe24(goal, distance):
    # A shorter auxiliary probe only on the slow final approach.
    # Both complete braking sweeps and full footprint margins remain in force.
    if goal < 1.5 and distance < 1.5:
        return round(max(0.40, min(0.56, distance - 0.56)), 5)
    return 0.56


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def check_state(f, now):
    if not f:
        return "NO_STATE"
    if not number(f.get("t")) or not 0 <= now - f["t"] <= FB_MAX:
        return "STATE_STALE"
    if f.get("error") != 0:
        return "STATE_ERROR"
    if f.get("mode") != 3:
        return "NEED_MODE_3"
    if not all(
        number(f.get(k)) for k in ("speed", "vz", "yaw", "gyro", "heading", "roll", "pitch", "qnorm")
    ):
        return "BAD_STATE"
    if not 0.90 < f["qnorm"] < 1.1 or max(abs(f["roll"]), abs(f["pitch"])) > 0.30:
        return "ATTITUDE"
    if (
        not 0 <= f["speed"] <= XY_WIRE_LIMIT
        or abs(f["vz"]) > VZ_WIRE_LIMIT
        or abs(f["yaw"]) > 0.65
        or abs(f["gyro"]) > 0.8
    ):
        return "FEEDBACK_LIMIT"
    return "OK"


def quiet(f):
    return (
        f["speed"] < 0.045 and abs(f["vz"]) < 0.08 and abs(f["yaw"]) < 0.055 and abs(f["gyro"]) < 0.085
    )


# The faster profile is selected at process launch, never by a perception packet.
FORWARD46 = (MAX_V, 0.60)


def horizon46(v, goal, distance):
    base = probe24(goal, distance)
    if v <= MAX_V:
        return base
    # 9 scan intervals at 10 Hz, plus reaction and model braking.
    return max(base, math.ceil((1.30 * v + v * v / (2 * 0.8)) * 1000) / 1000)


def cap46(goal, distance):
    # Taper towards the end of the far segment, model deceleration 0.32 m/s².
    room = max(0.0, distance - max(1.5, goal + 0.055))
    return min(
        0.60,
        round(
            max(MAX_V, math.sqrt((0.40 * 0.32) ** 2 + CLOSE_SPEED**2 + 2 * 0.32 * room) - 0.40 * 0.32), 6
        ),
    )
