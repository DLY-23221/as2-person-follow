"""Offline candidate trajectory evaluation. Body frame x forward, y left, yaw CCW."""

from dataclasses import dataclass, asdict
import numpy as np
from ground21 import pivot_inside
from path6 import CELL, MID, N, field, indices


@dataclass(frozen=True)
class Limits:
    # Provisional dimensions/limits for offline comparisons. Not certified AS2 limits.
    half_length: float = 0.36
    half_width: float = 0.189
    clearance: float = 0.04
    latency: float = 0.15
    decel: float = 0.8
    yaw_decel: float = 1.5
    max_step: float = 0.015
    support: float = 0.23

    side_clearance: float = 0.021  # Independent of fore/aft clearance and support tolerance.

    @property
    def sweep_half_width(self):
        return round(self.half_width + self.side_clearance, 6)

    def parameters(self):
        return asdict(self)


DEFAULT = Limits()


def trajectory(twist, cfg=DEFAULT, travel=0.0):
    """Continue the twist through reaction delay, then scale all components to zero.
    Virtual time is the integral of the scale, not wall time. Angular input is rad/s.
    travel>0 additionally tests a longer fixed distance for the common forward probe.
    """
    vx, vy, w = map(float, twist)
    params = asdict(cfg)
    v = np.hypot(vx, vy)
    if (
        not np.isfinite([vx, vy, w, travel, *params.values()]).all()
        or travel < 0
        or cfg.side_clearance < 0
        or any(v <= 0 for k, v in params.items() if k != "side_clearance")
    ):
        raise ValueError("INVALID_PARAMETERS")
    if v == 0 and w == 0:
        return np.zeros((1, 3)), 0.0, 0.0
    stop = cfg.latency + 0.5 * max(v / cfg.decel, abs(w) / cfg.yaw_decel)
    duration = max(stop, travel / v if travel and v else 0.0)
    # Hold current curvature for at least the stopping horizon. Extend a
    # tight, slow turn along its tangent instead of predicting a full circle.
    bend = duration
    if travel and w and vx > 0 and not vy:
        bend = min(duration, max(stop, 0.55 / abs(w)))
    edge_speed = v + abs(w) * np.hypot(cfg.half_length + cfg.clearance, cfg.sweep_half_width)
    length = edge_speed * bend + v * (duration - bend)
    if length > 6 or length / cfg.max_step > 1000:
        raise ValueError("HORIZON_OUT_OF_RANGE")
    n = max(1, int(np.ceil(length / cfg.max_step)))
    # Uniform edge-distance sampling keeps the padding valid on both sections.
    arc = np.linspace(0.0, length, n + 1)
    t = np.minimum(bend, arc / edge_speed)
    tail = np.maximum(0.0, arc - edge_speed * bend) if bend < duration else 0.0
    a = w * t
    # sinc gives the exact SE(2) solution even at zero yaw.
    k = t * np.sinc(a / (2 * np.pi))
    s, c = np.sin(a / 2), np.cos(a / 2)
    return (
        np.column_stack(
            [k * (vx * c - vy * s) + tail * np.cos(a), k * (vx * s + vy * c) + tail * np.sin(a), a]
        ),
        length / (2 * n),
        float(v * stop),
    )


def check_ground(floor_d, poses, twist, cfg, stance=None, rear=None, audit=None, forward_probe=False, *, rear_ground=None):
    """Sample the outward moving edges, including rear and swept corners."""
    vx, vy, w = twist
    L, B = cfg.half_length + cfg.clearance, cfg.sweep_half_width
    # Ground cells are 5 cm. Tiny tangential state jitter must not turn a
    # forward query into a rear visibility requirement. Check every edge that
    # sweeps at least half a cell along its normal and the leading edges even
    # for smaller steps. The collision check still uses the full exact twist.
    virtual = abs(poses[-1, 2] / w) if w else np.hypot(*poses[-1, :2]) / np.hypot(vx, vy)
    peak = max(abs(vx) + abs(w) * B, abs(vy) + abs(w) * L)
    minimum = min(0.5 * peak, CELL * 0.5 / virtual)
    edges = []
    for sign in (-1, 1):
        for y in np.linspace(-B, B, 7):
            if sign * (vx - w * y) >= minimum:
                edges.append([sign * L, y])
        for x in np.linspace(-L, L, 9):
            if sign * (vy + w * x) >= minimum:
                edges.append([x, sign * B])
    if not edges:
        return False
    if rear_ground is True:
        edges = [edge for edge in edges if edge[0] == -L]
        if not edges:
            return True
    elif rear_ground is False:
        edges = [edge for edge in edges if edge[0] > 0]
        if not edges:
            return True
    ex, ey = np.array(edges).T
    x, y, a = poses.T[:, :, None]
    c, s = np.cos(a), np.sin(a)
    i, j = indices(x + c * ex - s * ey, y + s * ex + c * ey)
    if min(i.min(), j.min()) < 0 or max(i.max(), j.max()) >= N:
        return False
    seen = floor_d[i, j] <= cfg.support
    if rear_ground is not None:
        seen |= (abs(i - MID) * CELL <= L + 1e-9) & (abs(j - MID) * CELL <= B + 1e-9)
    if forward_probe and vx > 0 and not vy:
        # Short measured, transition and command sweeps already validated.
        # Do not demand historical rear visibility for an optional long probe.
        # All forward samples and every occupied cell still count.
        seen |= (ex[None, :] <= 0) & (i <= MID)
    if rear is not None:
        # Only already traversed rear points. Never cover a missing front sample.
        seen |= (ex[None, :] <= 0) & (i <= MID) & (rear[i, j] <= cfg.support)
    if seen.all():
        return True
    if audit is not None:
        gap = np.where(seen, -1.0, floor_d[i, j])
        a0, b0 = np.unravel_index(gap.argmax(), gap.shape)
        audit["missing31"] = dict(
            support_m=cfg.support,
            farthest_m=round(float(gap[a0, b0]), 4),
            cell_xy_m=[round(float((u - MID) * CELL), 3) for u in (i[a0, b0], j[a0, b0])],
            largest_missing_edge_x_m=round(float(ex[(~seen).any(axis=0)].max()), 4),
            largest_missing_map_x_m=round(float((i[~seen].max() - MID) * CELL), 4),
            missing_samples=int((~seen).sum()),
            samples=int(seen.size),
            predicted_end=poses[-1].round(5).tolist(),
        )
    if pivot_inside(stance, poses, twist, cfg):
        # No synthetic floor. Remove the missing-rear veto only within the
        # already supported envelope. Current obstacle/drop checks ran first.
        front = ex > 0
        return bool(front.any() and seen[:, front].all())
    return False


def plan(
    occupied,
    ground,
    twist,
    cfg=DEFAULT,
    travel=0.0,
    floor_d=None,
    stance=None,
    bounds42=None,
    *,
    trial_heading=0.0,
    rear_ground=None,
    verified_tail=False,
    verified_tail_cells=13,
    retreat=False,
):
    if (
        occupied.shape != (N, N)
        or ground.shape != (N, N)
        or occupied.dtype != bool
        or ground.dtype != bool
    ):
        raise ValueError("INVALID_GRID")
    if twist is None:
        return dict(status="UNKNOWN_STATE", hits=[], poses=[])
    try:
        poses, pad, stop = trajectory(twist, cfg, travel)
    except ValueError as err:
        return dict(status="UNKNOWN_STATE", reason=str(err), hits=[], poses=[])
    if trial_heading:
        if not travel or not (0 < abs(trial_heading) <= 0.30) or not twist[2]:
            raise ValueError("invalid hypothetical turn")
        c, s = np.cos(trial_heading), np.sin(trial_heading)
        poses[:, :2] = poses[:, :2] @ np.array([[c, s], [-s, c]])
        poses[:, 2] += trial_heading
    info = dict(
        twist=np.asarray(twist).round(5).tolist(),
        poses=poses.round(5).tolist(),
        stop_m=round(stop, 4),
        sample_margin_m=round(pad, 5),
        hits=[],
    )
    if len(poses) == 1:
        return dict(status="IDLE", **info)
    L, B = cfg.half_length + cfg.clearance, cfg.sweep_half_width
    C = CELL / 2
    x, y, a = poses.T[:, :, None]
    c, s = np.cos(a), np.sin(a)
    ac, ass = abs(c), abs(s)
    out_of_grid = (abs(x) + ac * L + ass * B + pad > (MID + 0.5) * CELL) | (
        abs(y) + ass * L + ac * B + pad > (MID + 0.5) * CELL
    )
    # Four separating axes (world x/y and body x/y) for a rotated box and a full cell.
    cells = np.argwhere(occupied) - MID
    reach = np.hypot(L, B + (0.10 if travel else 0.0)) + np.hypot(C, C) + 2 * pad
    cells = cells[
        (cells[:, 0] * CELL >= x.min() - reach)
        & (cells[:, 0] * CELL <= x.max() + reach)
        & (cells[:, 1] * CELL >= y.min() - reach)
        & (cells[:, 1] * CELL <= y.max() + reach)
    ]
    px, py = cells.T * CELL
    vx, vy, w = twist
    refined = 0
    hx, hy = np.full(len(cells), C), np.full(len(cells), C)
    exact_side = np.zeros(len(cells), bool)
    if bounds42:
        for k, (i, j) in enumerate(cells):
            rect = bounds42.get((i, j))
            if rect is None:
                continue
            x0, y0, x1, y1 = rect
            if not (i * 50 - 25 <= x0 < x1 <= i * 50 + 25 and j * 50 - 25 <= y0 < y1 <= j * 50 + 25):
                raise ValueError("BAD_OBSTACLE_BOUNDS42")
            px[k], py[k] = (x0 + x1) / 2000.0, (y0 + y1) / 2000.0
            hx[k], hy[k] = (x1 - x0) / 2000.0, (y1 - y0) / 2000.0
            # For straight motion the side coordinate is constant. Retain
            # fore/aft interpolation margins and all margins during rotation.
            exact_side[k] = not w and not vy and hy[k] < C
            refined += 1
    info["wall_cells42"] = refined
    dx, dy = px - x, py - y
    along, across = abs(c * dx + s * dy), abs(-s * dx + c * dy)
    ra, rb = ac * hx + ass * hy, ass * hx + ac * hy
    ax, ay = abs(dx), abs(dy)

    def intersect(b, epsilon, length=L):
        lateral = np.where(exact_side, 1e-9, epsilon)
        return (
            (along <= length + ra + epsilon)
            & (across <= b + rb + lateral)
            & (ax <= length * ac + b * ass + hx + epsilon)
            & (ay <= length * ass + b * ac + hy + lateral)
        )

    contact = intersect(B, pad + 1e-9)
    if retreat and verified_tail and rear_ground is True and contact.any():
        # The straight rear route is already checked. A cell wholly on the
        # trailing half cannot consume the forward approach buffer. Keep the
        # physical body sweep (including interpolation) for drift and yaw.
        trailing = (px - hx > 0) & (c * dx + s * dy > ra)
        contact &= ~trailing | intersect(cfg.half_width, pad + 1e-9, cfg.half_length)
    # Pure translation only. Cells entirely beyond the physical trailing face
    # and receding cannot enter the swept body. Never exempt overlap or yaw.
    if w == 0:
        away = (np.sign(vx) * px < -cfg.half_length - C - 1e-9) | (
            np.sign(vy) * py < -cfg.half_width - C - 1e-9
        )
        contact[:, away] = False
    info["hits"] = cells[contact.any(axis=0)].tolist()
    if info["hits"]:
        info["first_step"] = int(np.flatnonzero(contact.any(axis=1))[0])
        return dict(status="TRAJECTORY_BLOCKED", **info)
    if out_of_grid.any():
        return dict(status="UNKNOWN_RANGE", **info)
    if travel:
        info["width_m"] = round(2 * B, 6)

        # Maximum centred rectangular sweep supported by the confirmed
        # observations. A lower bound on the map, not a wall-to-wall survey.
        def fits(b):
            eps = pad * np.hypot(L, b) / np.hypot(L, B) + 1e-9
            if (
                (abs(x) + L * ac + b * ass + eps > (MID + 0.5) * CELL)
                | (abs(y) + L * ass + b * ac + eps > (MID + 0.5) * CELL)
            ).any():
                return False
            return not intersect(b, eps).any()

        if refined:
            lo, hi = 0, 201
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if fits(B + mid / 2000.0):
                    lo = mid
                else:
                    hi = mid
            info["width_m"] = round(2 * B + lo / 1000.0, 6)
        else:
            for extra in (0.05, 0.10):
                if not fits(B + extra):
                    break
                info["width_m"] = round(2 * (B + extra), 6)
    if verified_tail and rear_ground is True:
        tail_x = x - L * c - B * ass
        tail_y = abs(y - L * s) + B * ac
        if (tail_x - pad < -(verified_tail_cells + .5) * CELL).any() or (tail_y + pad > 5.5 * CELL).any():
            return dict(status="UNKNOWN_GROUND", **info)
        return dict(status="CLEAR", **info)
    if floor_d is None:
        floor_d = field(ground)
    if not check_ground(floor_d, poses, twist, cfg, stance, audit=info,
                        forward_probe=travel > 0, rear_ground=rear_ground):
        return dict(status="UNKNOWN_GROUND", **info)
    return dict(status="CLEAR", **info)
