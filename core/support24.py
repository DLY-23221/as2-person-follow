"""Bound a gait transient by recent odometry. Never clear an obstacle or fill the map."""

from collections import deque
import math
import numpy as np
from path6 import MID


def relative(p, ref):
    c, s = math.cos(ref[2]), math.sin(ref[2])
    a, b = p[:2] - ref[:2]
    return np.array([c * a + s * b, c * b - s * a, math.remainder(p[2] - ref[2], math.tau)])


class Corridor:
    def __init__(self):
        self.recent = deque(maxlen=8)
        self.anchors = deque(maxlen=48)
        self.quiet_since = None

    def sample(self, env, pose, t, covered):
        # Rebuild only on direct measurements. No chaining through an unseen edge.
        if not covered or not np.isfinite(env.twist).all():
            self.recent.clear()
            self.anchors.clear()
            self.quiet_since = None
            return None
        self.recent.append((t, pose))
        while self.recent and t - self.recent[0][0] > 0.36:
            self.recent.popleft()
        if len(self.recent) < 3 or t - self.recent[0][0] < 0.18:
            return None
        t0, old = self.recent[0]
        net = relative(pose, old) / (t - t0)
        if (
            math.hypot(*env.twist[:2]) < 0.025
            and abs(env.twist[2]) < 0.05
            and np.linalg.norm(net[:2]) < 0.012
            and abs(net[2]) < 0.03
        ):
            if self.quiet_since is None:
                self.quiet_since = t
            if t - self.quiet_since >= 0.45:
                self.anchors.clear()
        else:
            self.quiet_since = None
        if not self.anchors:
            if self.quiet_since is None or np.linalg.norm(net[:2]) > 0.025 or abs(net[2]) > 0.05:
                return None
            self.anchors.append(pose)
        # Maintain a reference for at least one body length of observed travel.
        if relative(pose, self.anchors[-1])[0] >= 0.04:
            self.anchors.append(pose)
        while len(self.anchors) > 1 and relative(pose, self.anchors[1])[0] >= 0.72:
            self.anchors.popleft()
        return dict(
            net=net.tolist(), offset=relative(pose, self.anchors[0]).tolist(), window_s=round(t - t0, 4)
        )


def measured_history(env, cfg, command, label, twist, floor_d):
    # Check current obstacles and drops separately in the unmodified sweep first.
    if (
        env.diag.get("pose_model") != "ODOM_DELTA_ASSUMED"
        or getattr(env, "rear30", None) is None
        or label not in ("measured", "transition")
        or command[0] <= 0
        or command[1] != 0
        or abs(command[2]) > 0.09
        or not env.diag.get("registered")
        or not env.diag.get("support21", {}).get("corridor24")
    ):
        return False
    from ground21 import rear_distances
    from sweep16 import check_ground, trajectory

    rear = rear_distances(env)
    if rear is None:
        return False
    poses, _, _ = trajectory(twist, cfg)
    return check_ground(floor_d, poses, twist, cfg, rear=rear)


def support(env, cfg, command, label, poses, floor_d, brake_test=None, missing=None):
    """Only re-evaluate missing ground on measured/transition sweeps of forward plans."""
    info = env.diag.get("support21", {}).get("corridor24")
    if (
        not info
        or label not in ("measured", "transition")
        or command[0] <= 0
        or command[1] != 0
        or abs(command[2]) > 0.09
        or not env.diag.get("registered")
    ):
        return False
    u, v, w = env.twist
    dx, dy, da = info["offset"]
    x, y, a = info["net"]
    if not np.isfinite([u, v, w, dx, dy, da, x, y, a]).all():
        return False
    if math.hypot(u, v) > 0.28 or abs(w) > 0.22 or x < -0.015 or x > 0.20 or abs(y) > 0.04 or abs(a) > 0.12:
        return False
    short = None
    if u < -0.04 or abs(v) > 0.12:
        from sway31 import review

        short = review(env, cfg, command, brake_test, missing, info)
        if short is None:
            return False
    # A possible drop or unsupported leading edge always defeats this fallback.
    region = np.s_[MID - 11 : MID + 13, MID - 8 : MID + 9]
    if env.down[region].any():
        return False
    # One or two unconfirmed negative samples on *directly observed* ground
    # cannot establish missing ground behind the chassis. Never fill a missing cell.
    if env.weak[region].any():
        raw = env.diag.get("near18", [])
        if not raw or env.diag.get("near18_truncated", True) or env.diag.get("near18_total") != len(raw):
            return False
        items = [v for v in raw if v[10] & 2]
        cells = {tuple(v[8:10]) for v in items}
        if (
            not 1 <= len(items) <= 2
            or cells != set(map(tuple, (np.argwhere(env.weak) - MID).tolist()))
            or any(not (-110 <= v[7] < -90) or v[10] & 4 for v in items)
        ):
            return False
        for i, j in cells:
            a0, b0 = MID + i, MID + j
            if (
                i < 7
                or i > 18
                or abs(j) > 4
                or not env.floor[a0, b0]
                or not env.floor[a0 : a0 + 3, b0 - 1 : b0 + 2].all()
            ):
                return False
        info["observed_floor26"] = len(items)

    # Bound actual side and rear overhang separately. Only the leading edge may
    # extend forward and must still pass the independent floor/obstacle checks.
    def margin(horizon, forward, lateral, yaw):
        # The sagitta term bounds departure from a straight displacement.
        c, s = math.cos(da), math.sin(da)
        xm = dx + horizon * (c * forward - s * lateral)
        ym = dy + horizon * (s * forward + c * lateral)
        theta = da + horizon * yaw
        arc = 0.5 * horizon * horizon * math.hypot(forward, lateral) * abs(yaw)
        # |sin(theta)|<=|theta|; cos(theta)<=1. The linearized upper
        # envelope of corner overhang is convex, so test both endpoints.
        return max(abs(ym) + cfg.half_length * abs(theta), -xm + cfg.half_width * abs(theta)) + arc

    info["used_margin_m"] = float(
        max(margin(0, 0, 0, 0), margin(0.10, u, v, w), margin(cfg.latency + 0.1, x, y, a))
    )
    if short is not None:
        info["used_margin_m"] = max(info["used_margin_m"], margin(cfg.latency + 0.1, *short))
    if info["used_margin_m"] > cfg.clearance:
        return False
    return leading(cfg, poses, floor_d, info, label, short, u)


def leading(cfg, poses, floor_d, info, label, short=None, u=0):
    # Demand leading half coverage on the raw swept path, even during a backward sway.
    from path6 import indices, N

    px, py, ang = np.asarray(poses).T[:, :, None]
    ex, ey = np.meshgrid(
        np.linspace(0.15, cfg.half_length + cfg.clearance, 6),
        np.linspace(-cfg.sweep_half_width, cfg.sweep_half_width, 11),
    )
    c, s = np.cos(ang), np.sin(ang)
    i, j = indices(px + c * ex.ravel() - s * ey.ravel(), py + s * ex.ravel() + c * ey.ravel())
    if min(i.min(), j.min()) < 0 or max(i.max(), j.max()) >= N:
        return False
    covered = floor_d[i, j] <= cfg.support
    if short is not None and u < -0.04:
        # A contradictory backward spike can project the inner row under the body.
        # Test the complete current front strip and every newly exposed sample.
        # Only the already occupied interior behind that strip is exempt.
        X = px + c * ex.ravel() - s * ey.ravel()
        Y = py + s * ex.ravel() + c * ey.ravel()
        interior = (X >= 0) & (X < ex.min()) & (abs(Y) < cfg.half_width)
        interior[0, :] = False
        covered |= interior
    if not covered.all():
        return False
    if short is not None:
        info.setdefault("sway31", []).append(label)
    return True
