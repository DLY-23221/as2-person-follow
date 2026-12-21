"""Local, odometry-aligned floor. No persisted cell can authorize motion."""

import math
import time
from dataclasses import dataclass
import numpy as np
from path6 import CELL, MID, N, field
from terrain37 import MAX_AGE_S, MAX_TRAVEL_M, LOCAL, R

SIZE = 200
CENTER = SIZE // 2
MAX_GAP = 0.35


def motion_vote63(diag, previous_t, base, pose, twist):
    """Recover one bad velocity endpoint only with the matching three SDK states."""
    q = diag.get("short31")
    if not q or previous_t is None or diag.get("state_t") != q.get("t"):
        return False
    dt = q["window_s"]
    if not .06 <= dt <= .15 or abs(q["t"] - previous_t - dt) > .001:
        return False
    velocities = np.asarray(q["velocity"], float)
    if velocities.shape != (3, 2) or not np.isfinite(velocities).all():
        return False
    if not np.allclose(velocities[-1], twist[:2], atol=1e-5):
        return False
    c, s = math.cos(pose[2]), math.sin(pose[2])
    delta = (pose[:2] - base[:2]) @ np.array([[c, -s], [s, c]])
    net = np.asarray(q["net"][:2], float)
    if not np.isfinite(net).all() or np.linalg.norm(delta - dt * net) > .002:
        return False
    errors = np.linalg.norm(dt * velocities - delta, axis=1)
    return bool(np.count_nonzero(errors <= .018) >= 2)


@dataclass(frozen=True)
class Snapshot:
    dist: object
    t: float

    def distances(self, rot, shift, t):
        return self.dist if t == self.t else None


class Rolling:
    def __init__(self, *, pose_only=False):
        self.pose_only = pose_only
        self.times = np.full((2, 0, 0) if pose_only else (2, SIZE, SIZE), -np.inf)
        self.at = np.full_like(self.times, -np.inf)
        self.epoch = 0
        self.clear("START")

    def clear(self, why):
        self.times.fill(-np.inf)
        self.at.fill(-np.inf)
        self.prev = None
        self.state_t = None
        self.origin = None
        self.travel = 0.0
        self.reason = why
        self.epoch += 1

    def update(self, env, pose, t, seq):
        began = time.perf_counter()
        ns = env.diag.get("scan_ns")
        if not (type(ns) is int and ns > 0 and np.isfinite(t) and np.isfinite(pose).all()):
            self.clear("BAD_STAMP")
            return None
        # For a fast straight segment, validate a >55 mm displacement against
        # independent velocity samples in the odometry frame, including direction.
        vel = env.twist[:2]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        v = np.array([c * vel[0] - s * vel[1], s * vel[0] + c * vel[1]])
        bridge = False
        vote = False
        if self.prev:
            old, k, stamp, base, previous_v = self.prev
            dt = t - old
            dn = (ns - stamp) * 1e-9
            step = float(np.linalg.norm(pose[:2] - base[:2]))
            yaw = abs(math.remainder(pose[2] - base[2], math.tau))
            if seq <= k or dt <= 0 or dn <= 0:
                self.clear("CLOCK")
                return None
            corroborated = (
                step <= 0.60 * dt + 0.055
                and np.linalg.norm(pose[:2] - base[:2] - 0.5 * dt * (v + previous_v)) <= 0.025
            )
            if not (0.04 <= dt <= MAX_GAP and 0.04 <= dn <= MAX_GAP and abs(dt - dn) <= 0.055):
                self.clear("TIME_GAP")
            else:
                if (not corroborated and .055 < step <= .60 * dt + .055
                        and seq == k + 1 and yaw <= .07 and dt <= .165 and dn <= .165):
                    vote = motion_vote63(env.diag, self.state_t, base, pose, env.twist)
                if (step > .055 and not (corroborated or vote)) or yaw > .07:
                    self.clear("POSE_JUMP")
                else:
                    bridge = seq != k + 1 or dt > 0.165 or dn > 0.165
                    self.travel += step
        self.state_t = env.diag.get("state_t")
        self.prev = (t, seq, ns, pose.copy(), v)
        if self.pose_only:
            # R6.63 writes observations once, in the planner's odometry map.
            env.diag["map47"] = dict(
                epoch=self.epoch, reset=self.reason, bridge=bool(bridge),
                velocity_vote63=vote, distance_m=round(self.travel, 4),
                update_ms=round(1000 * (time.perf_counter() - began), 3),
            )
            self.reason = None
            return Snapshot(None, t), None, None, t
        center = np.rint(pose[:2] / CELL).astype(np.int64)
        if self.origin is None:
            self.origin = center.copy()
        offset = self.origin - center
        if np.max(abs(offset)) > 32:
            for layer in (self.times, self.at):
                layer[:] = np.roll(layer, tuple(offset), axis=(1, 2))
                for dim, n in enumerate(offset):
                    if n:
                        np.moveaxis(layer, dim + 1, 0)[
                            slice(0, n) if n > 0 else slice(n, None)
                        ] = -np.inf
            self.origin = center.copy()
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rot = np.array([[c, -s], [s, c]])
        shift = pose[:2] / CELL - self.origin + CENTER

        def coords(mask):
            return np.rint((np.argwhere(mask[LOCAL]) - R) @ rot.T + shift).astype(int).T

        hazard = env.occupied | env.down | env.weak
        i, j = coords(env.floor & ~hazard)
        # Vectorized assignment gives one vote per scan even when two cells round together.
        self.times[1, i, j] = self.times[0, i, j]
        self.times[0, i, j] = t
        self.at[1, i, j] = self.at[0, i, j]
        self.at[0, i, j] = self.travel
        if hazard.any():
            u, v = coords(hazard)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    self.times[:, u + a, v + b] = -np.inf
        # Query only the local neighbourhood, once for every candidate trajectory.
        lo = np.rint(shift).astype(int) - 20
        roi = np.s_[lo[0] : lo[0] + 41, lo[1] : lo[1] + 41]
        seen = (self.times[1][roi] >= t - MAX_AGE_S) & (self.at[1][roi] >= self.travel - MAX_TRAVEL_M)
        xy = np.rint((np.argwhere(seen) + lo - shift) @ rot).astype(int)
        flank = xy[(abs(xy[:, 0]) <= 8) & (abs(xy[:, 1]) >= 5) & (abs(xy[:, 1]) <= 8)]
        # Export two additional rows for R6.63 braking without changing
        # the legacy rear distance field or the grid used for walking.
        brake = xy[(xy[:, 0] >= -15) & (xy[:, 0] < -13) & (abs(xy[:, 1]) <= 6)]
        ok = (xy[:, 0] >= -13) & (xy[:, 0] <= 0) & (abs(xy[:, 1]) <= 10)
        grid = np.zeros((N, N), bool)
        grid[tuple((xy[ok] + MID).T)] = True
        grid &= ~hazard
        dist = field(grid) if grid.any() else None
        if dist is not None:
            dist.flags.writeable = False
        env.diag["map47"] = dict(
            epoch=self.epoch,
            reset=self.reason,
            bridge=bool(bridge),
            velocity_vote63=vote,
            distance_m=round(self.travel, 4),
            rear_cells=int(grid.sum()),
            side63=flank[~hazard[tuple((flank + MID).T)]].tolist(),
            rear=(np.argwhere(grid) - MID).tolist(),
            rear_brake63=brake[~hazard[tuple((brake + MID).T)]].tolist(),
            update_ms=round(1000 * (time.perf_counter() - began), 3),
        )
        self.reason = None
        return Snapshot(dist, t), None, None, t
