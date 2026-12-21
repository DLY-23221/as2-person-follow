"""AS2 R6.62. Distinguish current geometry, persistence and approach costs.
No access to the drive interface. Never modify the live collision grid.
"""

import math
import numpy as np
from grid50 import D, B, L, M, N, rot, scatter, rounded, distances


def classify(row):
    """Only sparsely supported inner fringes of off-axis positive BULK groups.
    Count *all* votes in the footprint, not each isolated cell. Missing, mixed,
    negative, wall, independent or protected evidence stays hard.
    """
    d = row.get("path", {})
    meta = d.get("evidence19", {})
    if (
        not d.get("registered")
        or d.get("near18_truncated", True)
        or not d.get("near18")
        or len(d["near18"]) != d.get("near18_total")
    ):
        return set()
    possible, keep = set(), set()
    for g in meta.get("clusters", ()):
        if g.get("decision") != "CONFIRMED":
            continue
        cells = {tuple(c) for c in g["cells"] if 5 <= c[0] <= 8 and 3 <= abs(c[1]) <= 4}
        if not cells:
            continue
        votes = g.get("body_votes48", [])
        cx, cy, _ = g["centre_mm"]
        counts = {(x, y): n for x, y, n in votes}
        total = sum(counts.values())
        if not (
            g.get("kind42") == "BULK"
            and g["sign"] == 1
            and not g.get("protect")
            and abs(cy) >= 350
            and cx > 0
            and g["count"] >= 10
            and g["points"] >= 100
            and 0 < total < min(100, 0.05 * g["points"])
            and all(
                k in counts and 0 < counts[k] <= 10 and k[1] * cy > 0 for k in cells
            )
            and all(5 <= x <= 8 and y * cy > 0 for x, y in counts)
        ):
            keep |= cells
            continue
        possible |= cells
    possible -= keep
    if not possible:
        return set()
    # The point log is an independent veto only. Never infer ground from a missing return.
    raw = d["near18"]
    for x, y in list(possible):
        points = [v for v in raw if v[8] == x and v[9] == y]
        if not 0 < len(points) <= 10 or any(
            not (v[10] & 1) or v[10] & (2 | 4 | 32) or v[7] < 200 for v in points
        ):
            possible.discard((x, y))
    return possible


def weak_pending(row):
    """Unconfirmed repeats on the OUTER corner can inhibit forward travel.
    Identify a subset eligible for review on straight, receding motion only.
    Use raw point counts because body_votes48 only exists on confirmed groups.
    """
    d = row["path"]
    pts = d.get("near18", [])
    if (
        not d.get("registered")
        or d.get("near18_truncated", True)
        or not pts
        or len(pts) != d.get("near18_total")
    ):
        return set()
    cells, veto = set(), set()
    for g in d["evidence19"]["clusters"]:
        side = {(i, j) for i, j in g["cells"] if 6 <= i <= 8 and abs(j) == 4}
        if not side:
            continue
        x, y, _ = g["centre_mm"]
        if not (
            g["decision"] == "PENDING"
            and g.get("kind42") == "BULK"
            and g["sign"] == 1
            and g["points"] >= 100
            and not g.get("protect")
            and x > 0
            and abs(y) >= 350
            and all(j * y > 0 for i, j in side)
            and not any(
                abs(i) <= 8
                and abs(j) <= 4
                and not (6 <= i <= 8 and abs(j) >= 3 and j * y > 0)
                for i, j in g["cells"]
            )
        ):
            veto |= side
            continue
        interior = [
            q for q in pts if 5 <= q[8] <= 8 and 3 <= abs(q[9]) <= 4 and q[9] * y > 0
        ]
        # Recheck the entire sparse fringe, including neighbouring cells.
        inside = {(i, j) for i, j in g["cells"] if abs(i) <= 8 and abs(j) <= 4}
        if (
            len(interior) >= min(100, 0.05 * g["points"])
            or any(
                not (0 < sum(tuple(q[8:10]) == k for q in interior) <= 10)
                for k in inside
            )
            or any(
                (q[10] & (2 | 4 | 32)) or not (q[10] & 1) or q[7] < 200
                for q in interior
            )
        ):
            veto |= side
            continue
        for k in side:
            returns = [q for q in interior if tuple(q[8:10]) == k]
            if 0 < len(returns) <= 10 and all(
                (q[10] & 1) and not (q[10] & (2 | 4 | 32)) and q[7] >= 200
                for q in returns
            ):
                cells.add(k)
            else:
                veto.add(k)
    return cells - veto


def approach(s, row, previous=None):
    """Anticipate a side obstacle before a confirmed boundary touches the body.
    Costs only. No unconfirmed group can be inserted into the collision layer.
    """
    hints = []
    lengths = [0, 0]
    prior = None
    for g in row["path"]["evidence19"]["clusters"]:
        if g["points"] < 100 or g["sign"] != 1:
            continue
        x, y, _ = g["centre_mm"]
        if not (280 <= x <= 1750 and 300 <= abs(y) <= 900):
            continue
        c = [
            (i, j)
            for i, j in g["cells"]
            if 7 <= i <= 32 and 5 <= abs(j) <= 13 and j * y > 0
        ]
        if len(c) < 4:
            continue
        if g["count"] < 2:
            # A wall splitting or merging resets the cluster counter. Preserve
            # only overlapping positive observations for steering cost.
            if previous is None:
                continue
            if prior is None:
                from scipy.spatial import cKDTree
                prior = cKDTree(previous.data[previous.data[:, 3] > 0, :2])
            pose = row["path"]["odom30"]
            xy = np.asarray(c) * D @ rot(pose[2]).T + pose[:2]
            matched = prior.query(xy, distance_upper_bound=.08)[0]
            c = [cell for cell, dist in zip(c, matched) if np.isfinite(dist)]
            if len(c) < 4:
                continue
            s.reclassified63 = True
        hints.extend(c)
        lengths[int(y > 0)] += len(c)
    if not hints:
        return
    soft = np.zeros_like(s.occ)
    q = np.asarray(hints) * D @ rot(s.yaw).T
    scatter(soft, s.cells(q), True)
    dist = distances(soft)
    # Space for a turn before the nose gets to the end of the free corridor.
    s.cost += 4.0 * np.maximum(0, 1 - dist / 0.60) ** 2
    s.flank62 = (
        -1 if lengths[0] > 2 * lengths[1] else (1 if lengths[1] > 2 * lengths[0] else 0)
    )
    s.hint62 = dist
    s.hint_cells62 = len(hints)
    s.approaching63 = any(i <= 22 and abs(j) <= 11 and j*s.flank62 > 0 for i, j in hints)


class Memory:
    """Carry source bounds through rolling-grid quantisation. Hard hits always win.
    A source cell is a full 5 cm square at its measured orientation. The
    bounding disc includes all four corners. For a straight retreat, project
    directly onto the current axes instead of adding another raster rounding.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.soft = np.zeros((N, N), bool)
        self.clear = np.zeros((N, N), np.uint8)
        self.review = np.zeros_like(self.clear)
        self.exact = {}
        self.front_only63 = np.zeros((N,N), bool)
        self.released = np.empty((0, 2), int)

    def update(
        self,
        grid,
        shift,
        p,
        t,
        old,
        new,
        ground,
        wall,
        raw,
        hits,
        fringe,
        guard,
        bulk,
        consecutive,
        reviewable=None,
        source62=None,
    ):
        if shift.any():
            for a in (self.soft, self.clear, self.review, self.front_only63):
                a[:] = np.roll(a, tuple(-shift), axis=(0, 1))
                for dim, k in enumerate(shift):
                    if k:
                        np.moveaxis(a, dim, 0)[
                            slice(-k, None) if k > 0 else slice(0, -k)
                        ] = 0
            self.exact = {
                (i - int(shift[0]), j - int(shift[1])): b
                for (i, j), b in self.exact.items()
                if 0 <= i - shift[0] < N and 0 <= j - shift[1] < N
            }

        def index(x):
            return rounded((x - grid.origin) @ grid.R) + M

        # Keep the union of original geometry, including neighbouring cells
        # mapped into the same world bin. Never generalise a soft edge to its neighbour.
        self.soft &= old
        self.front_only63 &= old
        if not consecutive:
            self.clear.fill(0)
            self.review.fill(0)
        if len(hits):
            ij = index(hits)
            m = np.zeros_like(old)
            scatter(m, ij[fringe], True)
            scatter(m, ij[~fringe], False)
            self.soft[new] = (m & (~old | self.soft) & (bulk > 0))[new]
        for k in list(self.exact):
            if not old[k] or not np.isfinite(wall[k]):
                del self.exact[k]
            elif self.exact[k]:
                # A neighbouring source can keep the bin occupied without
                # renewing every historical square which rounded into it.
                self.exact[k] = [b for b in self.exact[k] if b[3] >= t - 12.]
        if len(hits):
            local = (hits - p[:2]) @ rot(p[2])
            # Include the nose for precise in-place search. Any untracked
            # source disables precision recovery for the bin for this lifetime.
            choose = (
                (local[:, 0] >= 0.12)
                & (local[:, 0] <= 0.85)
                & ((abs(local[:, 1]) >= 0.14) | (local[:, 0] >= 0.395))
                & (abs(local[:, 1]) <= 0.36)
            )
            if source62 is not None:
                choose &= source62
            scatter(self.front_only63, ij[choose & (abs(local[:, 1]) < .14)], True)
            relevant = np.zeros_like(old)
            scatter(relevant, ij[choose], True)
            for i, j in self.exact:
                relevant[i, j] = True
            inside = ((ij >= 0) & (ij < N)).all(1)
            for k in np.flatnonzero(inside & relevant[tuple(ij.clip(0, N - 1).T)]):
                key = tuple(ij[k])
                if (
                    not choose[k]
                    or (source62 is None and not bulk[key])
                    or (old[key] and key not in self.exact)
                ):
                    self.exact[key] = None
                    continue
                bounds = self.exact.setdefault(key, [])
                if bounds is None:
                    continue
                # Keep a covering set of centres. Every merged point is within 3 mm.
                u, v = hits[k]
                for n, (a, b, yaw, seen) in enumerate(bounds):
                    if (u - a) ** 2 + (v - b) ** 2 <= 9e-6 and abs(p[2] - yaw) <= .01:
                        bounds[n] = (a, b, yaw, t)
                        break
                else:
                    if len(bounds) >= 48:
                        self.exact[key] = None
                    else:
                        bounds.append((float(u), float(v), float(p[2]), t))
        # Retire sparse historical tips with 4 positive floor observations
        # directly on the cell. Do not treat a nearby wall as a direct hit.
        # Any pending/current point in this same cell resets these votes.
        floor = self.soft & old & (ground == t) & ~new & np.isfinite(wall)
        if guard is not None:
            scatter(floor, index(guard), False)
        good = floor & (raw != t)
        # Only a reverse proposal may review sparse historical front tips.
        # A pending weak edge does NOT remove the obstacle from the map.
        allow = good.copy()
        if reviewable is not None and len(reviewable):
            scatter(allow, index(reviewable), True)
            allow &= floor
        self.review[~allow] = 0
        self.review[allow] = np.minimum(self.review[allow] + 1, 4)
        self.clear[~good] = 0
        self.clear[good] = np.minimum(self.clear[good] + 1, 4)
        self.released = np.argwhere(self.clear >= 4)
        if len(self.released):
            ix = tuple(self.released.T)
            wall[ix] = -np.inf
            self.soft[ix] = False
            self.clear[ix] = 0

    def attach(self, s, p, t, wall):
        # Only search uses the extra centres at the nose. Leave the existing
        # sources for other manoeuvres restricted to the original flanks.
        s.sources62 = {}
        s.scan_sources63 = {}
        for ij, b in self.exact.items():
            if not b or not s.occ[ij]:
                continue
            item = ([box[:3] for box in b], self.soft[ij].item(), float(t - wall[ij]))
            s.scan_sources63[ij] = item
            if not self.front_only63[ij]:
                s.sources62[ij] = item
        s.review62 = {
            tuple(k) for k in np.argwhere((self.review >= 4) & self.soft & s.occ)
        }
        s.pose62 = p.copy()
        s.released62 = len(self.released)


def separated(s, points, padding=0.0, *, receding=False):
    """For a straight retreat only. Resolve raster overhang, or old low-support
    front tips under repeated direct floor evidence. Never waive a current hit."""
    if not len(points):
        return True
    if not getattr(s, "sources62", None):
        return False
    from sweep16 import DEFAULT

    pose = s.pose62
    for key in map(tuple, s.cells(points)):
        if key not in s.sources62:
            return False
        b, soft, age = s.sources62[key]
        historical = (
            soft
            and padding == 0
            and age > 0
            and key in getattr(s, "review62", set())
            and hasattr(s, "live_grid62")
        )
        for u, v, yaw in b:
            d = yaw - pose[2]
            pad = 0.025 * (abs(math.cos(d)) + abs(math.sin(d))) + 0.0034 + padding
            x, y = (np.array([u, v]) - pose[:2]) @ rot(pose[2])
            if not np.isfinite([x, y, pad]).all() or x <= 0.15:
                return False
            if receding and hasattr(s, "live_grid62") and (
                x > DEFAULT.half_length + pad
                or (
                    x > pad
                    and abs(y) > DEFAULT.half_width + DEFAULT.side_clearance / 2 + pad
                )
            ):
                s.receding62 = True
                continue
            if x <= L + pad and abs(y) <= B + pad:
                # Every point of this *historical* square must be ahead
                # of the body centre. Its intersection with the translating
                # rectangle can only shrink. No lateral, yaw or forward entry.
                if not (historical and x >= 0.30 and abs(y) >= 0.184):
                    return False
                s.receding62 = True
    return True
