"""Local, flat indoor floor only. Points are in base axes x forward, y left, z up."""

from __future__ import annotations

import math

import cv2
import numpy as np

from audit63 import pack
from camera62 import confirm, overlay_points
from depth43 import ROT, TL
from echo63 import filter_points

CELL = 0.05
MID = 54
N = 2 * MID + 1
RADIUS = 0.50
STEPS = np.arange(0, 1.21, 0.08)
ROT32 = ROT["CAD_Z90"].T.astype(np.float32)
TL32 = TL.astype(np.float32)


def floor_plane(x, y, z):
    keep = (x > -0.20) & (x < 2.6) & (np.abs(y) < 1.95) & (z > -0.79) & (z < -0.13)
    x, y, z = x[keep], y[keep], z[keep]
    if len(z) < 80:
        return None
    # One low sample per 10 cm cell. A dense wall must not dominate a plane estimate.
    idx = np.floor((x + 0.20) * 10).astype(int) * 42 + np.floor((y + 2.0) * 10).astype(int)
    low = np.full(1300, 2.0, np.float32)
    np.minimum.at(low, idx, z)
    cells = np.flatnonzero(low < 1.0)
    if len(cells) < 36:
        return None
    X = np.column_stack(
        ((cells // 42 + 0.5) * 0.1 - 0.20, (cells % 42 + 0.5) * 0.1 - 2.0, np.ones(len(cells)))
    )
    Z = low[cells]
    # Fixed sampling makes replay deterministic. Check residuals against all occupied cells.
    picks = np.random.default_rng(60).integers(0, len(X), size=(48, 3))
    ok = np.abs(np.linalg.det(X[picks])) > 0.12
    if not ok.any():
        return None
    models = np.linalg.solve(X[picks[ok]], Z[picks[ok]][:, :, None])[:, :, 0]
    good = (np.linalg.norm(models[:, :2], axis=1) < 0.22) & (models[:, 2] < -0.20) & (models[:, 2] > -0.67)
    if not good.any():
        return None
    models = models[good]
    model = models[np.argmax((np.abs(X @ models.T - Z[:, None]) < 0.035).sum(axis=0))]
    for _ in range(2):
        inliers = np.abs(X @ model - Z) < 0.038
        if inliers.sum() < max(30, 0.30 * len(X)):
            return None
        if np.ptp(X[inliers, 0]) < 0.65 or np.ptp(X[inliers, 1]) < 0.60:
            return None
        model = np.linalg.lstsq(X[inliers], Z[inliers], rcond=None)[0]
    if not (-0.67 < model[2] < -0.20 and np.linalg.norm(model[:2]) < 0.215):
        return None
    return model, int(inliers.sum())


def indices(x, y):
    return np.rint(x / CELL).astype(int) + MID, np.rint(y / CELL).astype(int) + MID


def counts(x, y):
    i, j = indices(x, y)
    return np.bincount(i * N + j, minlength=N * N).reshape((N, N)).astype(np.float32)


def field(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * CELL


def occupied(x, y, mask):
    return occupancy(counts(x[mask], y[mask]))


def occupancy(bins):
    nearby = cv2.boxFilter(bins, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    return (bins > 0) & (nearby >= 3)


def nearest(mask):
    ij = np.argwhere(mask) - MID
    if not len(ij):
        return None, None
    d = (ij * ij).sum(axis=1)
    k = int(np.argmin(d))
    return round(math.sqrt(float(d[k])) * CELL, 3), [round(float(a) * CELL, 3) for a in ij[k]]


class Floor:
    def __init__(self, raw, segments=None, *, capture_stats=False, study=False):
        self.study = study
        self.capture_stats = capture_stats
        self.capture_input = None
        self.segments = segments
        self.overlay = None
        self.near_map = None
        self.info = {"status": "NO_SCAN"}
        self.valid = False
        self.cells = None
        if raw is None or raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 100:
            return
        raw = np.asarray(raw, dtype=np.float32)
        pts = raw @ ROT32 + TL32
        x, y, z = pts.T
        keep = (np.abs(x) < 2.61) & (np.abs(y) < 2.61) & (np.abs(z) < 1.6)
        x, y, z = x[keep], y[keep], z[keep]
        legacy = (
            (x >= 0) & (x * x + y * y >= 0.38**2) & (x * x + y * y <= 1.15**2) & (z >= -0.2) & (z <= 0.65)
        )
        self.info.update(status="NO_FLOOR", legacy_hits=int(legacy.sum()), local_points=len(x))
        plane = floor_plane(x, y, z)
        if plane is None:
            self.cells = (x, y, z)
            return
        (a, b, c), n = plane
        h = z - (a * x + b * y + c)
        self.build(x, y, h, (a, b, c), n, legacy)

    def build(self, x, y, h, plane, n, legacy):
        a, b, c = plane
        body = (np.abs(x) <= 0.36) & (np.abs(y) <= 0.19)
        floor = (np.abs(h) <= 0.05) & ~body
        candidate = (h >= 0.075) & (h <= 0.84) & ~body
        drop = (h < -0.09) & ~body
        positive = candidate
        pre_counts = counts(x[candidate | drop], y[candidate | drop])
        before = occupancy(pre_counts)
        audit = {} if self.capture_stats or self.study else None
        unfiltered_d, unfiltered_xy = nearest(before)
        old_count = int((legacy & candidate).sum())
        proposed, change = filter_points(x, y, h, candidate, plane, audit)
        candidate, rgb, data = confirm(x, y, h, plane, candidate, proposed, drop, self.segments)
        ground = counts(x[floor], y[floor]) > 0
        if self.study:
            from study65 import proposal

            old_dist, _ = nearest(occupied(x, y, candidate | drop))
            proposed, change, edge, veto = proposal(
                x, y, h, positive, plane, audit, pre_counts, ground, data, self.segments is not None
            )
            change["r64_blocked"] = bool(old_dist is not None and old_dist < RADIUS + 0.04)
            change["r64_nearest"] = old_dist
            candidate, rgb, data = confirm(x, y, h, plane, positive, proposed, drop, self.segments)
        change["proposed"] = change["removed"]
        change["removed"] -= rgb["kept_by_rgb"]
        if change["proposed"] and not change["removed"]:
            change["mode"] = "RGB_RETAINED"
        if "by_zone" in change:
            change["proposed_by_zone"] = change.pop("by_zone")
        occ = occupied(x, y, candidate | drop) if change["removed"] else before
        self.overlay = overlay_points(data, x, y, occ, indices)
        self.near_map = (before, occ)
        after_d, after_xy = nearest(occ)
        change.update(
            before_m=unfiltered_d,
            before_xy=unfiltered_xy,
            after_m=after_d,
            after_xy=after_xy,
            before_blocked=bool(unfiltered_d is not None and unfiltered_d < RADIUS + 0.04),
            after_blocked=bool(after_d is not None and after_d < RADIUS + 0.04),
        )
        if self.capture_stats:
            self.capture_input = (positive, candidate, drop, plane, data)
            self.info["near_audit"] = pack(audit, plane, positive, data, pre_counts, ground)
            if self.study:
                self.info["near_audit"]["edge65"] = edge
                self.info["near_audit"]["veto65"] = veto
                self.info["near_audit"]["strict68"] = audit["strict68"]
                self.info["near_audit"]["peak69"] = audit["peak69"]
                self.info["near_audit"]["peak_xyz5mm_count610"] = audit["locations610"]
        self.d = field(occ)
        self.g = field(ground)
        self.cells = (x, y, h)
        self.valid = True
        self.info.update(
            status="OK",
            floor=[round(float(t), 4) for t in (a, b, c)],
            inliers=n,
            echo=change,
            legacy_body=int((legacy & body).sum()),
            legacy_ground=int((legacy & floor).sum()),
            legacy_above_floor=old_count,
            rgb=rgb,
            occupied_cells=int(occ.sum()),
            floor_cells=int(ground.sum()),
            closest_m=round(min(3.0, float(self.d[MID, MID])), 3),
        )

    def sample(self):
        # Coarse relative geometry, including heights, for investigating a blocked view.
        if self.cells is None:
            return {}
        x, y, z = self.cells
        m = (np.abs(x) < 1.8) & (np.abs(y) < 1.6) & (np.abs(z) < 1.2)
        if not m.any():
            return {}
        cells = np.rint(np.column_stack((x[m], y[m], z[m])) / 0.05).astype(np.int16)
        # Count encoded cells in one pass instead of sorting all Nx3 tuples in the control loop.
        ii, jj, kk = cells.astype(np.int32).T
        flat = ((ii + 36) * 65 + jj + 32) * 49 + kk + 24
        freq = np.bincount(flat)
        bins = np.flatnonzero(freq)
        u = np.column_stack((bins // (65 * 49) - 36, (bins // 49) % 65 - 32, bins % 49 - 24))
        n = freq[bins]
        return {
            "unit_m": 0.05,
            "z_reference": "ground" if self.valid else "base",
            "voxels": np.column_stack((u, n)).tolist(),
        }

    def choose(self, bearing, last, travel=True):
        if not self.valid:
            return self.info["status"], 0.0, 0.0
        # Inflated circular swept footprint includes the rear while yawing.
        if self.d[MID, MID] < RADIUS + 0.04:
            return "BODY_BLOCKED", 0.0, 0.0
        if not travel:
            return "ROTATE_CLEAR", 0.0, 0.0
        direct = float(np.clip(0.60 * bearing, -0.32, 0.32))
        angles = np.unique(np.clip(direct + np.radians([0, -15, 15, -30, 30, -45, 45, -55, 55]), -0.94, 0.94))
        u, v = np.cos(angles)[:, None], np.sin(angles)[:, None]
        i, j = indices(u * STEPS, v * STEPS)
        collision = self.d[i, j] < (RADIUS + 0.04)
        # Positive floor observations on both sides of the proposed path. Unknown is not clear.
        ray = np.array([0.56, 0.80, 1.04])[None, :, None]
        sides = np.array([-0.20, 0.0, 0.20])[None, None, :]
        idx = indices(
            u[:, :, None] * ray - v[:, :, None] * sides, v[:, :, None] * ray + u[:, :, None] * sides
        )
        holes = self.g[idx] > 0.23
        choices = []
        options = []
        for k, angle in enumerate(angles):
            hit = np.flatnonzero(collision[k])
            reach = STEPS[hit[0]] if len(hit) else 1.32
            missing = np.flatnonzero(holes[k].any(axis=1))
            if len(missing):
                reach = min(reach, (0.0, 0.46, 0.72)[missing[0]])
            reach = float(reach)
            options.append([round(float(math.degrees(angle)), 1), round(reach, 2)])
            if reach < 0.56:
                continue
            # Prefer a clear, direct path. Penalize changing sides on successive scans.
            turn = abs(angle - direct)
            score = min(1.12, reach) - 0.42 * turn - 0.11 * abs(angle - last)
            if (
                getattr(self, "prefer_direct", False)
                and turn < 1e-6
                and abs(direct) < 0.05
                and reach >= 0.56
                and not len(missing)
            ):
                score += 0.65
            # Read-only short approach. No relaxation of collision, floor or minimum reach.
            if (
                hasattr(self, "goal_travel")
                and turn < 1e-6
                and not len(missing)
                and reach >= self.goal_travel + 0.12
            ):
                score += 1.0
            choices.append((score, reach, float(angle)))
        self.info["routes_deg_m"] = options
        if not choices:
            return "PATH_BLOCKED" if collision.any() else "FLOOR_UNKNOWN", 0.0, 0.0
        _, reach, angle = max(choices)
        return ("DIRECT" if abs(angle - direct) < 0.05 else "DETOUR"), angle, reach
