"""Ground evidence for local motion. Never add occupancy clearance and never feed
an inferred ground cell back into the current-scan echo classifier."""

from support24 import Corridor
from map47 import Rolling
from collections import deque
import math
import numpy as np
from path6 import CELL, MID, N, indices, field
from terrain37 import RearMap, HISTORY_S

FLOOR_MIN = 4


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def warp(points, old, new):
    xy = (points - MID) * CELL
    xy = (xy @ rotation(old[2]).T + old[:2] - new[:2]) @ rotation(new[2])
    i, j = indices(*xy.T)
    valid = (i >= 0) & (j >= 0) & (i < N) & (j < N)
    occ = np.zeros((N, N), bool)
    occ[i[valid], j[valid]] = True
    return occ


def pose_of(f):
    return [float(f["position"][0]), float(f["position"][1]), float(f["heading"])]


class GroundMemory:
    def __init__(self, online=False):
        self.online = Rolling() if online else None
        self.advance47 = False
        self.still47 = 0
        self.past = deque(maxlen=4)
        self.stance = None
        self.last = None
        self.corridor = Corridor()
        self.rear30 = deque()
        self.rear37 = RearMap()

    def break_history(self):
        if self.online:
            self.online.clear("INVALID_INPUT")
            self.stance = None
            self.advance47 = False
            self.still47 = 0
        self.interrupt()

    def interrupt(self):
        # Reset consecutive observations only. The map checks the next pose and timestamps.
        self.still47 = 0
        self.past.clear()
        self.last = None
        self.corridor = Corridor()
        self.rear30 = deque()
        self.rear37 = RearMap()

    def sample(self, env, f, t, seq):
        env.rear37 = None
        env.rear30 = None
        pose = np.asarray(pose_of(f), float)
        stable = (
            env.diag.get("registered")
            and f.get("mode") == 3
            and not f.get("error", 1)
            and np.isfinite(pose).all()
            and env.diag.get("imu_error", 1) <= 0.035
            and abs(f["pitch"]) < 0.20
            and abs(f["roll"]) < 0.20
        )
        raw = env.floor
        support = raw.copy()
        env.diag["support21"] = note = dict(reused=0, pivot=False, position=pose.tolist())
        if not stable or not raw.any():
            self.break_history()
            return support
        if self.last is not None:
            prev, n, p0 = self.last
            yaw = abs(math.remainder(float(pose[2] - p0[2]), math.tau))
            if (
                n + 1 != seq
                or not 0.04 <= t - prev <= 0.165
                or np.linalg.norm(pose[:2] - p0[:2]) > 0.055
                or yaw > 0.07
            ):
                self.interrupt()
        self.last = (t, seq, pose)
        if self.online:
            env.rear37 = self.online.update(env, pose, t, seq)
            if env.rear37 is None or env.diag["map47"]["reset"]:
                self.stance = None
                self.advance47 = False
                self.still47 = 0
        else:
            env.rear37 = self.rear37.update(env, pose, t)
        if self.online and self.online.pose_only:
            # R6.63 integrates the full scan in grid50. Retain the stance
            # reference without building the older corridor and rear maps.
            self._stance(env, pose, note, self._covered(raw))
            return support
        # Require two earlier independent observations after transporting actual
        # measured floor to the current frame. Histories cannot extend themselves.
        votes = np.zeros(raw.shape, np.uint8)
        keep = ~(env.occupied | env.down | env.weak)
        for stamp, p, pts in self.past:
            if 0 < t - stamp <= 0.35:
                votes += warp(pts, p, pose)
        rows = np.arange(N)[:, None] - MID
        reuse = (votes >= 2) & (rows <= 8) & ~raw & keep
        support |= reuse
        note["reused"] = int(reuse.sum())
        self.past.append((t, pose, np.argwhere(raw & keep)))
        # A stationary pose anchors the body already supported by the floor.
        # Do not slide this reference with each yaw sample. Refresh on observed
        # forward travel only, with a measured floor across the leading edge.
        covered = self._covered(raw)
        note["corridor24"] = self.corridor.sample(env, pose, t, covered)
        # Retain only direct observations for one body length at the slow
        # approach speed. Negative evidence invalidates the affected patch.
        env.rear30 = None
        roi = np.s_[MID - 12 : MID + 13, MID - 10 : MID + 11]
        if not covered or env.down[roi].any():
            self.rear30.clear()
        else:
            if env.weak[roi].any():
                # Preserve the veto this scan. Invalidate old samples in the
                # local 3x3 neighbourhood without wiping unrelated rear terrain.
                from scipy.spatial import cKDTree

                xy = (np.argwhere(env.weak[roi]) - np.array([12, 10])) * CELL
                tree = cKDTree(xy @ rotation(pose[2]).T + pose[:2])
                self.rear30 = deque((ts, q, v[tree.query(v)[0] > 2 * CELL]) for ts, q, v in self.rear30)
            while self.rear30 and (
                t - self.rear30[0][0] > HISTORY_S
                or np.linalg.norm(pose[:2] - self.rear30[0][1][:2]) > 0.72 + 0.23
            ):
                self.rear30.popleft()
            # Bounded batches in body coordinates. Reproject once per query.
            # No history ever enters the live front map or the echo classifier.
            if self.rear30 and not env.weak[roi].any():
                env.rear30 = (tuple(self.rear30), pose)
            direct = np.argwhere((raw & keep)[roi]) - np.array([12, 10])
            if len(direct) and not env.weak[roi].any():
                self.rear30.append((t, pose, direct * CELL @ rotation(pose[2]).T + pose[:2]))
        self._stance(env, pose, note, covered)
        return support

    @staticmethod
    def _covered(raw):
        face = raw[MID + 8 : MID + 12, MID - 5 : MID + 6]
        tiles = np.lib.stride_tricks.sliding_window_view(face, (3, 3))
        return bool((tiles.sum(axis=(-1, -2)) >= FLOOR_MIN).all())

    def _stance(self, env, pose, note, covered):
        vx, vy, w = env.twist
        if covered and (
            (self.stance is None and math.hypot(vx, vy) < 0.03 and abs(w) < 0.05)
            or (vx > 0.04 and abs(vy) < 0.04)
        ):
            self.stance = pose.copy()
        if self.online and env.rear37 is not None:
            # Re-anchor only after actual forward travel, never ratchet by rotating in place.
            if covered and vx > 0.04 and abs(vy) < 0.04 and self.stance is not None:
                if not self.advance47:
                    self.start47 = pose.copy()
                self.advance47 = True
            quiet = covered and math.hypot(vx, vy) < 0.03 and abs(w) < 0.05
            self.still47 = self.still47 + 1 if quiet else 0
            if self.advance47 and self.still47 >= 3:
                step = (pose[:2] - self.start47[:2]) @ rotation(self.start47[2])
                if (
                    step[0] >= CELL
                    and abs(step[1]) <= step[0]
                    and abs(math.remainder(pose[2] - self.start47[2], math.tau)) <= 0.07
                ):
                    self.stance = pose.copy()
                    env.diag["map47"]["settled"] = True
                self.advance47 = False
        if self.stance is not None and covered and math.hypot(vx, vy) < 0.03:
            note["distance"] = float(np.linalg.norm(pose[:2] - self.stance[:2]))
            note["yaw"] = math.remainder(float(pose[2] - self.stance[2]), math.tau)
            note["pivot"] = True


def rear_distances(env):
    history, pose = env.rear30
    points = np.concatenate([q[2] for q in history])
    scans = np.repeat(np.arange(len(history)), [len(q[2]) for q in history])
    local = (points - pose[:2]) @ rotation(pose[2])
    i, j = indices(*local.T)
    ok = (i >= MID - 13) & (i <= MID) & (abs(j - MID) <= 10)
    # Count independent scans, not duplicate samples.
    codes = np.unique(scans[ok] * N * N + i[ok] * N + j[ok])
    grid = np.bincount(codes % (N * N), minlength=N * N).reshape(N, N) >= 2
    grid &= ~(env.weak | env.down | env.occupied)
    if not grid.any():
        return None
    return field(grid)


def pivot_inside(note, poses, twist, cfg):
    """Use the existing padded footprint only for a small in-place yaw."""
    if (
        not note
        or not note.get("pivot")
        or abs(twist[2]) > 0.15
        or math.hypot(*twist[:2]) >= 0.03
        or abs(twist[2]) < 1e-5
    ):
        return False
    radius = math.hypot(cfg.half_length, cfg.half_width)
    # Rigid displacement upper bound, cumulative from the last supported stance.
    disp = note["distance"] + np.max(
        np.linalg.norm(poses[:, :2], axis=1) + radius * np.abs(poses[:, 2] + note["yaw"])
    )
    return bool(disp <= cfg.clearance)
