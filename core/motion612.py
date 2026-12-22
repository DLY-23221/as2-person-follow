"""Read-only time diagnostics. Sensor clocks are never subtracted from each other."""

from __future__ import annotations
import math
import numpy as np
from link43 import unpack
from path6 import TL32, ROT32, MID, N, CELL
from route611 import ProfileEcho


def decode(raw, stamp, *, channels=None):
    ns, h, w, step, row, be, offs, data, fields = unpack(raw, with_fields=True)
    if ns != stamp:
        raise ValueError("STAMP_MISMATCH")

    def col(off, kind):
        return np.ndarray(
            (h, w), dtype=(">" if be else "<") + kind, buffer=data, offset=off, strides=(row, step)
        ).reshape(-1)

    xyz = np.column_stack([col(o, "f4") for o in offs]).astype("f", copy=False)
    base = xyz @ ROT32 + TL32
    tag = next((name for name in ("timestamp", "time", "t", "offset_time") if name in fields), None)
    note = {"field": tag, "points": len(base)}
    if tag is None:
        return base, None, dict(note, status="NO_POINT_TIME")
    offset, kind, count = fields[tag]
    dtype = {6: "u4", 7: "f4", 8: "f8"}.get(kind)
    if (
        count != 1
        or not dtype
        or offset + np.dtype(dtype).itemsize > step
        or any(offset < o + 4 and o < offset + np.dtype(dtype).itemsize for o in offs)
    ):
        return base, None, dict(note, status="BAD_TIME_FIELD")
    times = col(offset, dtype).astype(float)
    if not np.isfinite(times).all():
        return base, None, dict(note, status="NONFINITE_TIME")
    lo, hi = float(times.min()), float(times.max())
    note.update(raw_min=lo, raw_max=hi)
    units = [
        (unit, m)
        for unit, m in (("s", 1.0), ("ms", 1e-3), ("us", 1e-6), ("ns", 1e-9))
        if 0.04 <= (hi - lo) * m <= 0.145
    ]
    if len(units) != 1:
        return base, None, dict(note, status="TIME_SPAN_UNKNOWN")
    unit, m = units[0]
    if channels is not None:
        channels.update(laser_xyz=xyz, timestamp=times)
        for name, code, fmt in (("ring",4,"u2"), ("intensity",7,"f4")):
            off, kind, count = fields.get(name, (-1,0,0))
            end = off + np.dtype(fmt).itemsize
            if (kind == code and count == 1 and 0 <= off < end <= step
                    and not any(off < o+4 and o < end for o in offs)
                    and not (off < offset+np.dtype(dtype).itemsize and offset < end)):
                channels[name] = col(off,fmt)
    delta = (times - hi) * m
    if len(np.unique(delta[:: max(1, len(delta) // 400)])) < 8 and len(np.unique(delta)) < 8:
        return base, None, dict(note, status="TIME_COARSE")
    return (
        base,
        delta,
        dict(
            note,
            status="OK",
            unit_guess=unit,
            span_ms=round(-1000 * float(delta.min()), 3),
            reversals=int((np.diff(times) < 0).sum()),
        ),
    )


def rotation(angles):
    """Body to local odometry basis. Rz(yaw) Ry(pitch) Rx(roll)."""
    a, b, c = np.moveaxis(np.asarray(angles), -1, 0)
    sa, sb, sc = np.sin(a), np.sin(b), np.sin(c)
    ca, cb, cc = np.cos(a), np.cos(b), np.cos(c)
    values = [
        cc * cb,
        cc * sb * sa - sc * ca,
        cc * sb * ca + sc * sa,
        sc * cb,
        sc * sb * sa + cc * ca,
        sc * sb * ca - cc * sa,
        -sb,
        cb * sa,
        cb * ca,
    ]
    return np.stack(values, axis=-1).reshape(np.shape(a) + (3, 3))


def phase(row):
    if not row or row.get("speed") is None or not row.get("gyro"):
        return "NO_STATE"
    move = row["speed"] >= 0.045
    turn = max(abs(row["gyro"][2]), abs(row.get("yaw_speed") or 0.0)) >= 0.08
    return ("MOVE_TURN" if move else "TURN") if turn else ("MOVE" if move else "STILL")


def align_clock(rows, key, rate=1.0):
    """Infer a host receive proxy for each independent source, retain the residual."""
    if not rows:
        return np.array([]), np.array([])
    rx = np.array([r["t"] for r in rows])
    src = np.array([int(r.get(key) or 0) for r in rows], dtype=np.int64)
    valid = src > 0
    # A reset of the source clock invalidates the time model. An individual
    # missing or repeated stamp is a local exclusion, not a session-wide one.
    if valid.sum() < 3 or (np.diff(src[valid]) < 0).any():
        return rx, np.full(len(rx), np.inf)
    ids = np.flatnonzero(valid)
    valid[ids[1:][np.diff(src[ids]) == 0]] = False
    rel = (src - src[ids[0]]) * 1e-9 * rate
    proxy = rel + np.percentile((rx - rel)[valid], 10)
    residual = rx - proxy
    if not valid.all():
        proxy[~valid] = np.interp(np.flatnonzero(~valid), np.flatnonzero(valid), proxy[valid])
        start, end = np.flatnonzero(valid)[[0, -1]]
        proxy[:start] = proxy[start] + (rx[:start] - rx[start])
        proxy[end + 1 :] = proxy[end] + (rx[end + 1 :] - rx[end])
        residual[~valid] = np.inf
    return proxy, residual


class Timeline:
    def __init__(self, rows, rate=1.0):
        self.rate = rate
        self.rows = rows
        self.t, self.lag = align_clock(rows, "source_ns", rate)
        self.valid = np.array(
            [
                bool(
                    r.get("rpy")
                    and r.get("gyro")
                    and r.get("velocity")
                    and r.get("quat")
                    and 0.90 < np.linalg.norm(r["quat"]) < 1.1
                    and not r.get("error", 1)
                )
                for r in rows
            ],
            bool,
        )
        self.angles = np.unwrap(np.array([r.get("rpy") or [0.0] * 3 for r in rows]).reshape(-1, 3), axis=0)
        self.vel = np.array([r.get("velocity") or [0.0] * 3 for r in rows]).reshape(-1, 3)
        self.pos = np.array([r.get("position") or [np.nan] * 3 for r in rows]).reshape(-1, 3)
        self.position_mode = "NO_STATE"
        if not len(rows):
            return
        # Prefer measured positions over a guessed velocity convention. A constant
        # zero position stream is common on systems without odometry.
        d = np.linalg.norm(np.diff(self.pos[:, :2], axis=0), axis=1)
        speed = np.linalg.norm(self.vel[:, :2], axis=1)
        travelled = np.sum(speed[1:] * np.diff(self.t) / self.rate)
        if (
            np.isfinite(self.pos).all()
            and travelled > 0.05
            and 0.35 * travelled < d.sum() < 2.0 * travelled
            and np.percentile(d, 99) < 0.14
        ):
            self.position_mode = "ODOM_DELTA_ASSUMED"
        else:
            self.position_mode = "INTEGRATED_BODY_VELOCITY_ASSUMED"
            v = np.einsum("nij,nj->ni", rotation(self.angles), self.vel)
            self.pos = np.vstack(
                (
                    np.zeros(3),
                    np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(self.t)[:, None] / self.rate, axis=0),
                )
            )

    def nearest(self, t):
        if not len(self.rows):
            return None
        i = int(np.argmin(abs(self.t - t)))
        if abs(self.t[i] - t) > 0.075 or not self.valid[i]:
            return None
        return self.rows[i]

    def sample(self, t, delta):
        start = t + float(delta.min()) * self.rate
        i = np.searchsorted(self.t, start, side="right") - 1
        j = np.searchsorted(self.t, t, side="left")
        if i < 0 or j >= len(self.t):
            raise ValueError("NO_BRACKET")
        z = slice(i, j + 1)
        if not self.valid[z].all() or np.max(abs(self.lag[z])) > 0.035:
            raise ValueError("STATE_CLOCK")
        if np.max(np.diff(self.t[z])) > 0.095:
            raise ValueError("STATE_GAP")
        if np.max(np.linalg.norm(np.diff(self.pos[z], axis=0), axis=1)) > 0.16:
            raise ValueError("ODOM_JUMP")
        if np.max(abs(np.diff(self.angles[z], axis=0))) > 0.24:
            raise ValueError("ATTITUDE_JUMP")
        # 1 ms integration lookup, applied at the nearest individual sample time.
        idx = np.rint(-delta * 1000).astype(np.int32)
        q = t - np.arange(idx.max() + 1) * 0.001 * self.rate

        def interp(values):
            return np.column_stack([np.interp(q, self.t[z], v) for v in values[z].T])

        return idx, interp(self.angles), interp(self.pos)


def deskew(points, times, line, end, *, rays=None):
    idx, angles, positions = line.sample(end, times)
    rot = rotation(angles)
    rr = rot[0].T @ rot
    tr = (positions - positions[0]) @ rot[0]
    if rays is not None:
        # Same relative transform and time index as each deskewed endpoint.
        rays["origin"] = (rr @ TL32 + tr).astype("f")[idx]
    out = np.einsum("nij,nj->ni", rr.astype("f")[idx], points) + tr.astype("f")[idx]
    pose = np.r_[positions[0, :2], angles[0, 2]]
    return out, pose, angles[0]


def transport(grid, old, new):
    """Re-express old environment evidence once in the current scan axes."""
    xy = np.argwhere(grid) - MID
    if not len(xy):
        return grid.copy()
    fixed = (xy[:, 0] >= 7) & (xy[:, 0] <= 9) & (abs(xy[:, 1]) <= 1)

    def r(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s], [s, c]])

    idx = xy[~fixed]
    world = (idx * CELL) @ r(old[2]).T + old[:2]
    xy[~fixed] = np.rint((world - new[:2]) @ r(new[2]) / CELL).astype(int)
    xy = xy + MID
    xy = xy[((xy >= 0) & (xy < N)).all(1)]
    ret = np.zeros_like(grid)
    ret[tuple(xy.T)] = True
    return ret


class RegisteredEcho(ProfileEcho):
    def __init__(self):
        super().__init__()
        self.ledger = {}
        self.pose = None

    def clear(self):
        super().clear()
        self.ledger = {}

    def update(self, f):
        pose = self.pose
        if pose is None:
            self.clear()
        else:
            # Reproject from original timestamps. Never resample previous warps.
            for i, (stamp, _, _) in enumerate(self.samples):
                past, hit, guard = self.ledger[stamp]
                if np.linalg.norm(pose[:2] - past[:2]) > 1.5:
                    self.clear()
                    break
                self.samples[i] = (stamp, transport(hit, past, pose), transport(guard, past, pose))
        result = super().update(f)
        if self.samples and pose is not None:
            stamp, h, g = self.samples[-1]
            self.ledger[stamp] = (pose.copy(), h, g)
            self.ledger = {k: self.ledger[k] for k, _, _ in self.samples}
        elif pose is None:
            self.clear()
        return result
