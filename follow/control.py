"""PID following. Positive x points forward, positive yaw points left."""

from __future__ import annotations

import math

ZERO = (0.0, 0.0, 0.0)


class PID:
    def __init__(self, gains, limit):
        self.kp, self.ki, self.kd = gains
        self.limit = limit
        self.clear()

    def clear(self):
        self.integral = 0.0
        self.prev = None
        self.slope = 0.0

    def tick(self, e, dt):
        if self.prev is not None and dt > 0:
            self.slope = 0.7 * self.slope + 0.3 * (e - self.prev) / dt
        self.prev = e
        new = self.integral + dt * e
        raw = self.kp * e + self.ki * new + self.kd * self.slope
        if abs(raw) < self.limit or e * raw < 0:
            self.integral = new
        return max(-self.limit, min(raw, self.limit))


class Follower:
    def __init__(self, cfg):
        self.c = cfg["control"]
        self.v = PID(self.c["kp_ki_kd_v"], self.c["max_v"])
        self.w = PID(self.c["kp_ki_kd_w"], self.c["max_w"])
        self.reset()

    def reset(self):
        self.v.clear()
        self.w.clear()
        self.last = None
        self.count = 0

    def tick(self, estimate, stamp, reason="OK"):
        if reason != "OK" or estimate is None:
            self.reset()
            return ZERO, reason if reason != "OK" else "NO_RANGE"
        d, a = estimate.distance, estimate.bearing
        if not all(map(math.isfinite, [stamp, d, a])) or estimate.x <= 0 or d < self.c["stop_near_m"]:
            self.reset()
            return ZERO, "TOO_NEAR_OR_INVALID"
        if self.last is not None and (stamp <= self.last or stamp - self.last > 0.6):
            self.reset()
        dt = 0.0 if self.last is None else stamp - self.last
        self.last = stamp
        self.count += 1
        if self.count < self.c["confirmations"]:
            return ZERO, "CONFIRM_RANGE"
        if abs(a) <= self.c["yaw_deadband_rad"]:
            self.w.clear()
            w = 0.0
        else:
            w = self.w.tick(a, dt)
        err = d - self.c["distance_m"]
        if abs(a) >= self.c["rotate_only_rad"] or err <= self.c["distance_deadband_m"]:
            self.v.clear()
            v = 0.0
        else:
            v = max(0.0, self.v.tick(err, dt)) * math.cos(a)
        return (v, 0.0, w), "PID" if v or w else "HOLD"
