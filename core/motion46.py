"""Per-task target velocity, soft path costs and a bounded in-place replanning attempt."""

from collections import deque
from statistics import median
from math import sin, cos, hypot, isfinite, atan2
from dataclasses import replace
import numpy as np
from limits6 import MAX_V, CLOSE_SPEED
from path6 import MID, CELL
from sweep16 import plan, trajectory


class Pace:
    def __init__(self):
        self.samples = deque(maxlen=6)

    def apply(self, r, p, world):
        r.pop("motion46", None)
        pose = world.diag.get("odom30") if world else None
        tile = (r.get("path") or {}).get("map47") or {}
        if not (
            p["valid"]
            and p["cmd"][0] > 0
            and not tile.get("reset") and not r.get("review63")
            and pose is not None
            and len(pose) == 3
            and all(type(v) in (float, int) and isfinite(v) for v in (*pose, r.get("x_m"), r.get("y_m")))
        ):
            self.samples.clear()
            return
        x, y, a = pose
        u, v = r["x_m"], r["y_m"]
        c, s = cos(a), sin(a)
        key = p["task"], p["track"], tile.get("epoch")
        t = r["t_s"]
        if self.samples:
            k, n, t0, _, _ = self.samples[-1]
            if key != k or n + 1 != p["seq"] or not 0.04 <= t - t0 <= 0.165:
                self.samples.clear()
        self.samples.append((key, p["seq"], t, x + c * u - s * v, y + s * u + c * v))
        if len(self.samples) < 4:
            return
        # Theil-Sen estimate from measured points. Discard adjacent pairs for stride noise.
        # Project absolute walking velocity onto the current robot-to-person ray.
        length = max(1e-6, hypot(u, v))
        dx, dy = (c*u - s*v)/length, (s*u + c*v)/length
        speeds = [
            ((b[3] - a[3]) * dx + (b[4] - a[4]) * dy) / (b[2] - a[2])
            for i, a in enumerate(self.samples)
            for b in list(self.samples)[i + 2 :]
        ]
        vel = median(speeds)
        mad = median(abs(q - vel) for q in speeds)
        ff = max(0.0, vel - 2 * mad)
        vx, _, yaw = p["cmd"]
        gap = p["distance"] - p["goal"]
        cap = CLOSE_SPEED if p["goal"] < 1.5 and p["distance"] < 1.5 else MAX_V
        # Spend only remaining command headroom. Restore some angular derating
        # if the target is pulling away. Keep the distance taper and all sweeps.
        add = ff * 0.6 * max(0, 1 - abs(p["error_px"]) / 338)
        proposed = max(vx, min(cap, 0.52 * gap, vx + add))
        p["cmd"][0] = round(proposed, 6)
        r["motion46"] = dict(
            v_target=round(vel, 4),
            departing64=round(max(0., ff - .04), 4),
            mad=round(mad, 4),
            base=vx,
            requested=p["cmd"][0],
            cap=cap,
            shadow_only_mps=round(min(0.90, max(vx, ff + 0.28 * max(0, gap))), 4),
            limited=bool(ff > cap),
        )


def nearby(world):
    pts = (np.argwhere(world.occupied) - MID) * CELL
    return pts[(pts[:, 0] >= 0.30) & (pts[:, 0] <= 1.45) & (abs(pts[:, 1]) < 0.90)]


def room(pts, cmd, limit, look):
    # Soft ranking only. True oriented rectangle, ground and braking checks are separate.
    poses = trajectory(cmd, limit, look)[0]
    x, y, a = poses[::4].T
    # Look along the front edge, including locations reached before the next turn.
    dx = pts[:, 0, None] - x - 0.40 * np.cos(a)
    dy = pts[:, 1, None] - y - 0.40 * np.sin(a)
    return round(float(np.sqrt((dx * dx + dy * dy).min())), 4)


class Escape:
    def __init__(self):
        self.used = 0.0
        self.side = 0
        self.origin = None
        self.key = None

    def choose(self, r, p, world, first, pts, d, limit, bounds):
        pose = world.diag.get("odom30")
        if (
            first["status"] != "TRAJECTORY_BLOCKED"
            or first.get("first_step") == 0
            or pose is None
            or len(pose) != 3
            or not np.isfinite(pose).all()
            or not len(pts)
        ):
            return
        k = p["task"], p["track"]
        x, y, a = pose
        if self.key != k or hypot(x - self.origin[0], y - self.origin[1]) > 0.21:
            self.key = k
            self.origin = (x, y, a)
            self.side = 0
            self.used = 0.0
        left, right = (
            min([float(np.hypot(u - 0.55, v - sign * 0.28)) for u, v in pts] + [1.0]) for sign in (1, -1)
        )
        side = 1 if left > right else -1
        if abs(left - right) < CELL or (self.side and side != self.side):
            return
        delta = atan2(sin(a - self.origin[2]), cos(a - self.origin[2]))
        speed = 0.07 if p["goal"] < 1.5 and p["distance"] < 1.5 else 0.14
        if (
            self.used >= 0.30
            or abs(delta) >= 0.30
            or (p["error_px"] * side < 0 and abs(p["error_px"]) > 240)
        ):
            return
        cmd = [0.0, 0.0, side * speed]
        # Check the entire prospective pivot, with no inferred ground allowance.
        check = plan(
            world.occupied,
            world.floor,
            cmd,
            replace(limit, latency=0.30 / speed),
            0.0,
            d,
            world.diag.get("support21"),
            bounds42=bounds,
        )
        if check["status"] != "CLEAR":
            return
        self.side = side
        self.used += speed * 0.165
        return cmd, dict(
            left=round(left, 4),
            right=round(right, 4),
            budget=round(self.used, 5),
            yaw=round(delta, 5),
            sweep="CLEAR",
            cmd=cmd.copy(),
        )
