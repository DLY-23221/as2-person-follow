"""Direction preference only. Never writes occupancy or returns motion authority."""

import math
import numpy as np
from sweep16 import trajectory


class Guide:
    def __init__(self):
        self.clear()

    def clear(self):
        self.key = self.pose = self.last = self.contact = None
        self.side = 0

    def observe(self, r, p, world, pts, cf):
        info = world.diag.get("map47")
        od = world.diag.get("odom30")
        if not info or od is None or not world.diag.get("strict32") or not np.isfinite(od).all():
            self.clear()
            return None
        key = (p["task"], p["track"], info["epoch"])
        t = r["t_s"]
        if self.key != key or not 0 < t - self.last <= 0.35:
            self.clear()
        self.key = key
        self.last = t
        yaw = od[2]
        if self.side:
            angle = math.remainder(yaw - self.pose[2], math.tau)
            if t - self.pose[3] > 3.0 or math.dist(od[:2], self.pose[:2]) > 0.65 or abs(angle) > 0.45:
                self.side = 0
        if not len(pts) and not self.side:
            return None
        # Limit discretionary steering near the image boundary. Do not change any stop condition.
        if p["distance"] < 1.5 or abs(p["error_px"]) > 240:
            return None
        close = pts[(pts[:, 0] <= 1.32) & (abs(pts[:, 1]) <= 0.52)] if len(pts) else []
        if not len(close) and not self.side:
            return None
        speed = round(min(0.18, p["cmd"][0]), 6)
        if speed <= 0:
            return None
        look = round(min(1.0, p["distance"] - 0.56), 5)

        def clearance(side):
            if not len(pts):
                return 0.90
            # Rank clearance along the entire leading edge, with extra weight on
            # the next half metre. Actual 42 cm sweeps run separately on the full grid.
            poses = trajectory([speed, 0.0, speed * side], cf, look)[0]
            x, y, a = poses[::4].T
            c, s = np.cos(a), np.sin(a)
            dx = pts[:, 0, None] - x
            dy = pts[:, 1, None] - y
            long = c * dx + s * dy
            cross = c * dy - s * dx
            edge = np.hypot(long - 0.40, np.maximum(0, abs(cross) - cf.sweep_half_width))
            return float(np.minimum(0.90, edge.min(axis=0)).mean())

        left, right, straight = [clearance(side) for side in (1, -1, 0)]
        bias = 0.045 * self.side
        side = 1 if left + bias > right - bias else -1
        best = left if side == 1 else right
        if not len(close):
            side = self.side
        if not self.side and (best <= straight + 0.008 or abs(left - right) < 0.015):
            return None
        if self.side and best < straight - 0.025 and len(close):
            return None
        return dict(
            side=side,
            previous=self.side,
            left=round(left, 4),
            right=round(right, 4),
            straight=round(straight, 4),
            source="OBSERVED" if len(close) else "PREFERENCE",
            look=look,
            speed=speed,
            recent=self.contact is not None and 0 < t - self.contact <= 1.0,
        )

    def remember(self, g, side):
        if side != self.side:
            self.side = side
            self.pose = (*g.diag["odom30"], self.last)


def preview_turn(escape, guide, r, p, world, d, cf, bounds, probe, meta):
    from sweep16 import plan

    od = world.diag["odom30"]
    key = (p["task"], p["track"])
    if escape.key != key or math.dist(od[:2], escape.origin[:2]) > 0.21:
        escape.key, escape.origin, escape.side, escape.used = key, tuple(od), 0, 0.0
    delta = math.remainder(od[2] - escape.origin[2], math.tau)
    side = guide["side"]
    if (escape.side and escape.side != side) or side * (guide["left"] - guide["right"]) <= 0:
        return
    speed = 0.14
    budget = escape.used + speed * 0.165
    remain = 0.30 - max(abs(delta), escape.used)
    if remain < 0.085 or budget > 0.30:
        return
    # Only score the continuation. The planner always rechecks it from the actual
    # pose on the next scan. Do not rotate stale obstacles into the live grid.
    for angle in (0.12, 0.21, 0.29):
        if angle > remain:
            continue
        onward = plan(
            world.occupied,
            world.floor,
            [0.18, 0.0, side * 0.18],
            cf,
            probe,
            d,
            None,
            bounds42=bounds,
            trial_heading=side * angle,
        )
        meta.setdefault("turn_tests48", []).append([round(side * angle, 2), onward["status"]])
        if onward["status"] != "CLEAR":
            continue
        cmd = [0.0, 0.0, side * speed]
        return cmd, dict(
            cmd=cmd.copy(),
            sweep="CLEAR",
            budget=budget,
            yaw=delta,
            left=guide["left"],
            right=guide["right"],
            onward_yaw=side * angle,
        )
