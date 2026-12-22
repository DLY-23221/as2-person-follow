"""Distinguish body-fixed returns from a measured wall's connected residual.

Only R6.63 with current joint filtering. This review cannot establish free
ground, clear a wall, or invalidate an independently observed obstacle.
"""
from collections import deque
import math

import numpy as np
from scipy.spatial import cKDTree
from path6 import MID, TL32, indices
from strict32 import Strict32


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def log_near(diag):
    """Keep the original log prefix plus the entire review area for diagnosis."""
    rows = diag.get("near18", ())
    if len(rows) <= 2048:
        return diag
    # Include both sides of each rounding boundary. These rows are for the
    # report only and must never turn a truncated scan into a complete one.
    roi = [p for p in rows if 225 <= p[3] <= 475 and 125 <= abs(p[4]) <= 325]
    return dict(diag, near18=rows[:2048], near18_truncated=True, echo_roi63=roi)


def repeat_density(points, samples, i, j):
    """A dense return needs both a comparable count and a tighter 3-D signature."""
    if (len(points) > 20 or np.ptp(points[:, 2]) > 15
            or max(np.ptp(points[:, 0]), np.ptp(points[:, 1])) < 20):
        return False
    comparable = 0
    support = np.zeros(len(points), int)
    for tree, _ in samples:
        if tree is None:
            continue
        x, y = indices(tree.data[:, 0] / 1000., tree.data[:, 1] / 1000.)
        n = np.count_nonzero((x == MID+i) & (y == MID+j))
        comparable += n >= .8 * len(points)
        support += tree.query(points[:, :3], distance_upper_bound=5.)[0] < 5.
        if comparable >= 3 and (support >= 3).all():
            return True
    return False


class EchoReview:
    def __init__(self):
        self.history = deque(maxlen=144)
        self.last = None
        self.anchor = None

    def apply(self, diag, seq, t):
        a = diag["evidence19"]
        rows = diag.get("near18")
        pose = np.asarray(diag.get("odom30"), float)
        if (not diag.get("registered") or not diag.get("joint29", {}).get("applied")
                or pose.shape != (3,)
                or not np.isfinite([*pose, t]).all()):
            self.history.clear()
            self.last = None
            self.anchor = None
            return set()
        if self.last:
            k, last_t, last_pose = self.last
            if (seq != k + 1 or not .04 <= t-last_t <= .165
                    or np.linalg.norm(pose[:2]-last_pose[:2]) > .12
                    or abs(math.remainder(pose[2]-last_pose[2], math.tau)) > .08):
                self.history.clear()
                self.anchor = None
        self.last = (seq, t, pose)
        # Keep the original parallax samples while the robot stays at the
        # same pose and complete scans still corroborate them. Never learn a
        # reference at rest, or clear any cell on an incomplete observation.
        if self.anchor is not None:
            origin, last_match = self.anchor
            if (t-last_match > 20. or np.linalg.norm(pose[:2]-origin[:2]) > .03
                    or abs(math.remainder(pose[2]-origin[2], math.tau)) > .06):
                self.anchor = None
        if self.anchor is None:
            while self.history and t-self.history[0][0] > 90.:
                self.history.popleft()
        if (diag.get("near18_truncated", True) or rows is None
                or len(rows) != diag.get("near18_total")):
            return set()
        R = rotation(pose[2])
        xyz = np.asarray(rows, dtype=float).reshape(-1, 11)
        # Strict32 bins millimetre-rounded points. The audit bins before
        # rounding, which can put the same point across a cell boundary.
        i, j = indices(xyz[:, 3] / 1000., xyz[:, 4] / 1000.)
        xyz[:, 8], xyz[:, 9] = i - MID, j - MID
        # Match the undeskewed returns in the sensor frame. Use corrected
        # coordinates for cell membership. Only fully logged cells are eligible.
        offset = xyz[:, :3] - TL32 * 1000.
        near = ((xyz[:, 8] >= 5) & (xyz[:, 8] <= 9)
                & (abs(xyz[:, 9]) >= 3) & (abs(xyz[:, 9]) <= 6))
        lateral = np.minimum(abs(xyz[:, 4]), abs(xyz[:, 1]))
        level = (abs(offset[:, 2]) <= 4.) & (abs(xyz[:, 5] - TL32[2]*1000.) <= 4.)
        valid = (near & np.isin(xyz[:, 10], (1, 17)) & (xyz[:, 7] >= 300)
                 & ((lateral >= 175) | ((lateral >= 140) & level))
                 & (offset[:, 2] >= -10.) & (offset[:, 2] <= 55.)
                 & (abs(offset[:, 0]) < 190.))
        old = np.asarray(a["confirmed"], float).reshape(-1, 2)
        occupied = .05 * old @ R.T + pose[:2]
        removed = set()
        if old.size and valid.any():
            removed = self.review(a, xyz, near, valid, level, pose, R)
            if removed:
                self.anchor = (self.anchor[0] if self.anchor else pose.copy(), t)
        # Keep spatially separated samples. Standing still cannot train a
        # reference, nor can a review feed its cleared grid back into history.
        if not self.history or np.linalg.norm(self.history[-1][1][:2]-pose[:2]) >= .012:
            tree = cKDTree(xyz[valid, :3]) if valid.any() else None
            self.history.append((t, pose.copy(), tree, occupied))
        return removed

    def review(self, a, xyz, near, valid, level, pose, R):
        candidates, veto = {}, set()
        planes = a.get("geometry42", {}).get("planes", ())
        for g in a["clusters"]:
            cells = {tuple(k) for k in g["cells"] if 5 <= k[0] <= 9 and 3 <= abs(k[1]) <= 6}
            if not cells:
                continue
            ref = g.get("plane42")
            kind = g.get("kind42")
            if (kind not in ("BRANCH", "BULK") or g["sign"] != 1 or g.get("protect")
                    or g.get("decision") != "CONFIRMED" or g.get("points", 0) < 400
                    or abs(g["centre_mm"][1]) < 450):
                veto |= cells
                continue
            if kind == "BRANCH":
                if not isinstance(ref, int) or not 0 <= ref < len(planes):
                    veto |= cells
                    continue
                plane = planes[ref]
                side_ok = (plane["offset_mm"] >= 450 and abs(plane["normal_xyz"][1]) >= .85
                           and all(j*plane["normal_xyz"][1] > 0 for _, j in cells))
            else:
                # No fitted face. Only a large lateral cloud with an independently
                # occupied outer flank can contribute a body-fixed reflection.
                cy = g["centre_mm"][1]
                side_ok = (g["points"] >= 2000 and ref is None
                           and all(j*cy > 0 for _, j in cells)
                           and sum(j*cy > 0 and abs(j) >= 9 for _, j in g["cells"]) >= 2)
            if not side_ok:
                veto |= cells
                continue
            for key in cells:
                if key in candidates:
                    veto.add(key)
                candidates[key] = g
        keys = candidates.keys() - veto
        if not keys:
            return set()
        # Require forward parallax and repeated matches at the same sensor
        # coordinates. Prior occupancy at the same *world* location vetoes it.
        past, distant = [], []
        for _, p, tree, occ in self.history:
            forward = (pose[:2]-p[:2]) @ R[:, 0]
            yaw = abs(math.remainder(pose[2]-p[2], math.tau))
            if .22 <= forward <= .75 and yaw <= .4:
                past.append((tree, occ))
            elif .75 < forward <= 1.5 and yaw <= .65:
                distant.append((tree, occ))
        if len(past) < 5:
            return set()
        world = cKDTree(np.vstack([occ for _, occ in past + distant]))
        points = xyz[near]
        matches = np.zeros(len(points), int)
        # At the inside edge of the 20 cm cell insist on a tighter 3-D
        # match in three past, spatially separated scans.
        tol = np.where(np.minimum(abs(points[:, 1]), abs(points[:, 4])) < 189, 8., 14.)
        outer = abs(points[:, 9]) >= 4
        normal = valid[near] & outer
        for tree, _ in past:
            if tree is not None:
                matches += tree.query(points[:, :3], distance_upper_bound=14.)[0] < tol
                if np.all(matches[normal] >= 3):
                    break
        ok = normal & (matches >= 3)
        # Only a thin return at sensor height may use a longer baseline.
        # It must belong to a branch independently matched at short range.
        extra = valid[near] & level[near] & ~ok
        if extra.any() and len(distant) >= 3:
            q = points[extra, :3]
            count = np.zeros(len(q), int)
            for tree, _ in distant:
                if tree is not None:
                    count += tree.query(q, distance_upper_bound=8.)[0] < 8.
                    if np.all(count >= 3):
                        break
            ok[extra] = count >= 3
        removed = set()
        for side in (-1, 1):
            same = points[:, 9]*side > 0
            # A narrow, lightly sampled extension near the sensor height.
            fixed = same & ok & ~extra
            if not 12 <= same.sum() < 100 or fixed.sum() < 10:
                continue
            # An unrelated higher return on the same side cannot invalidate
            # evidence elsewhere. Any mixed cell itself stays occupied.
            whole = (ok[same].mean() >= .8 and np.ptp(points[same, 2]) <= 55
                     and np.ptp(points[same, 4]) >= 65)
            patch = (np.ptp(points[fixed, 4]) >= 45 and np.ptp(points[fixed, 0]) >= 45
                     and np.min(points[same, 2]) >= 55
                     and np.isin(points[same, 10], (1,17)).all())
            for i, j in sorted(keys):
                if j*side <= 0:
                    continue
                at = (points[:, 8] == i) & (points[:, 9] == j)
                n_points = int(at.sum())
                if not n_points or not ok[at].all():
                    continue
                if n_points > 12 and not repeat_density(points[at], past + distant, i, j):
                    continue
                g = candidates[i,j]
                if not whole or g["kind42"] == "BULK":
                    if (not patch or extra[at].any() or abs(j) < 4 or abs(j) > 5
                            or n_points > 12 or np.ptp(points[at, 2]) > 25
                            or points[at, 7].min() < 300):
                        continue
                if extra[at].any():
                    linked = (same & ok & ~extra & (abs(points[:, 8]-i) <= 1)
                              & (abs(points[:, 9]-j) <= 2))
                    if sum(candidates.get(tuple(k)) is g and tuple(k) in keys
                           for k in points[linked, 8:10]) < 3:
                        continue
                if any(x == i and y == j and n > n_points for x,y,n in g.get("body_votes48", ())):
                    continue
                if world.query(.05 * np.array([i,j]) @ R.T + pose[:2])[0] <= .08:
                    continue
                index = g["cells"].index([i,j])
                g["cells"].pop(index)
                if "cell_height_mm63" in g:
                    g["cell_height_mm63"].pop(index)
                g.setdefault("soft_cells", []).append([i,j])
                g.setdefault("echo63", []).append([i,j])
                removed.add((i,j))
        if removed:
            a["confirmed"] = [cell for cell in a["confirmed"] if tuple(cell) not in removed]
            a.setdefault("bulk", []).extend([list(k) for k in sorted(removed)])
        return removed


class JointStrict63(Strict32):
    def reset(self):
        super().reset()
        self.echoes = EchoReview()

    def observe(self, world, points, seq, t, ns):
        world = super().observe(world, points, seq, t, ns)
        for i, j in self.echoes.apply(world.diag, seq, t):
            world.occupied[MID+i, MID+j] = False
            world.bulk[MID+i, MID+j] = True
        return world
