"""AS2 front occupancy refinement. Same input format in live use and R6.18 replay.
Every removal is traced. Unsupported, crowded and unobserved cells keep their verdict.
"""

from collections import Counter
import numpy as np
from path6 import MID
from returns14 import features
from association20 import Recent
from risk22 import physical_risk
from ground21 import FLOOR_MIN
from echo25 import screen

CONFIRM_FRAMES = 10


def groups(xyz):
    """Membership in three-sample patches, per point. Coordinates are integer mm.
    Separate duplicate returns, including duplicates on opposite bin boundaries.
    Tall supports require a common upright column, not just the same grid cell.
    """
    if len(xyz) > 128:
        # Same exact triplet test without an NxNx3 array on larger scans.
        from scipy.spatial import cKDTree
        from scipy.sparse import csr_matrix

        rows, cols = [], []
        for i, around in enumerate(cKDTree(xyz).query_ball_point(xyz, 40)):
            v = np.asarray(around)
            v = v[np.sum((xyz[v] - xyz[i]) ** 2, axis=1) >= 100]
            if len(v) < 2:
                continue
            d = xyz[v, None] - xyz[v]
            ends = v[(np.einsum("ijk,ijk->ij", d, d) >= 100).any(axis=1)]
            rows.extend([i] * len(ends))
            cols.extend(ends)
        edges = csr_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(len(xyz), len(xyz)))
        return edges.maximum(edges.T)
    d = np.abs(xyz[:, None, :] - xyz[None, :, :])
    d2 = np.einsum("ijk,ijk->ij", d, d)
    distinct = d2 >= 10**2
    local = distinct & (d2 <= 40**2) & (d[:, :, 2] <= 40)
    # A centre needs two distinct neighbours, each no more than 4 cm
    # away. Require all three positions to be pairwise distinct.
    # A continuous column can extend further through intermediate samples.
    links = np.zeros_like(local)
    for i in np.flatnonzero(local.sum(axis=1) >= 2):
        v = np.flatnonzero(local[i])
        ends = v[distinct[np.ix_(v, v)].any(axis=1)]
        links[i, ends] = links[ends, i] = True
    return links


def components(links):
    if hasattr(links, "indptr"):
        from scipy.sparse.csgraph import connected_components

        _, labels = connected_components(links, directed=False)
        for label in np.unique(labels[links.getnnz(axis=1) > 0]):
            yield np.flatnonzero(labels == label)
        return
    rest = set(np.flatnonzero(links.any(axis=1)).tolist())
    while rest:
        stack = [rest.pop()]
        group = []
        while stack:
            i = stack.pop()
            group.append(i)
            add = rest.intersection(np.flatnonzero(links[i]).tolist())
            stack.extend(add)
            rest.difference_update(add)
        yield np.asarray(sorted(group), int)


class Streaks:
    """One-to-one associations. No accumulation within a frame or across misses."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.tracks = []

    def update(self, centres, seq, t, twist):
        # Centres are [body x, body y, height above current floor], in mm.
        # Integrate the average measured planar velocity for only this interval.
        prior = []
        if self.last is not None:
            n, stamp, vel = self.last
            dt = t - stamp
            if n + 1 == seq and 0.04 <= dt <= 0.165:
                vx, vy, w = (vel + np.asarray(twist)) * 0.5
                a = w * dt
                c, s = np.cos(a), np.sin(a)
                rotation = np.array([[c, s], [-s, c]])
                delta = (
                    1000
                    * dt
                    * np.sinc(a / (2 * np.pi))
                    * np.array(
                        [
                            vx * np.cos(a / 2) - vy * np.sin(a / 2),
                            vy * np.cos(a / 2) + vx * np.sin(a / 2),
                        ]
                    )
                )

                def predict(p):
                    return np.r_[rotation @ (p[:2] - delta), p[2]]

                prior = [(predict(p), predict(anchor), count) for p, anchor, count in self.tracks]
        self.last = (seq, t, np.array(twist, float))
        self.tracks = [(p, p, 1) for p in centres]
        options = []
        for i, p in enumerate(centres):
            for j, (q, anchor, count) in enumerate(prior):
                if (
                    np.linalg.norm(p[:2] - q[:2]) <= 50
                    and abs(p[2] - q[2]) <= 40
                    and np.linalg.norm(p[:2] - anchor[:2]) <= 90
                    and abs(p[2] - anchor[2]) <= 65
                ):
                    options.append((float(np.linalg.norm(p - q)), i, j))
        used = set()
        for _, i, j in sorted(options):
            if j in used or self.tracks[i][2] > 1:
                continue
            used.add(j)
            _, anchor, count = prior[j]
            # After confirmation, follow a slowly shifting visible surface.
            self.tracks[i] = (
                centres[i],
                anchor if count < CONFIRM_FRAMES else centres[i],
                min(CONFIRM_FRAMES, count + 1),
            )
        return [v[2] for v in self.tracks]


def distances(bank, raw_mm):
    f = features(raw_mm.astype(float) * 0.001)
    return np.maximum(*(tree.query(f, distance_upper_bound=2.0)[0] for tree in bank.trees))


def separate_dense(p, report, result):
    import cv2

    # Existing >40 local guard. Only split when a cell by itself exceeds
    # this bound. With 50 mm grid spacing, patches linked within 40 mm
    # cannot cross a missing cell. Never clear the dense component.
    i, j = (p[:, 8:10] + MID).T
    bins = np.zeros(result.shape, np.int32)
    np.add.at(bins, (i, j), 1)
    if bins.max() <= 40:
        return p
    _, tags = cv2.connectedComponents((bins > 0).astype(np.uint8), connectivity=8)
    hold = np.isin(tags, np.unique(tags[bins > 40]))
    for a, b in np.argwhere(hold & result).tolist():
        report["immediate"].append([a - MID, b - MID, "DENSE_COMPONENT"])
    return p[~hold[i, j]]


class Confirmation:
    def __init__(self):
        self.streaks = Streaks()
        self.recent = Recent()
        self.counter = 0
        self.pose30 = None
        self.scan_ns = None

    def reset(self):
        self.streaks.reset()
        self.pose30 = None
        self.recent = Recent()
        self.scan_ns = None

    def apply(self, occupied, floor, drops, diag, stamp, bank, twist, seq=None, weak=None):
        self.counter += 1
        if seq is None:
            seq = self.counter
        result = occupied.copy()
        report = diag["evidence19"] = {
            "changed": [],
            "reasons": {},
            "status": "KEEP",
            "threshold": CONFIRM_FRAMES,
            "clusters": [],
            "immediate": [],
            "pending": [],
            "confirmed": [],
        }

        def keep(status):
            # Reset obstacle streaks but keep this valid pose as a seed for
            # the next displacement. Otherwise a fast first frame latches KEEP.
            here = self.pose30
            self.reset()
            if (
                status == "MOTION_LIMIT"
                and here is not None
                and here[0] == seq
                and diag.get("pose_model") == "ODOM_DELTA_ASSUMED"
            ):
                self.pose30 = here
            report["status"] = status
            return result

        if not np.isfinite([diag.get("anchor_match", 0), diag.get("imu_error", 1)]).all():
            return keep("UNRELIABLE")
        if (
            not diag.get("registered")
            or round(diag.get("anchor_match", 0),4) < 0.98
            or diag.get("imu_error", 1) > 0.035
        ):
            return keep("UNRELIABLE")
        if diag.get("near18_truncated", True) or "near18" not in diag:
            return keep("INCOMPLETE")
        if not np.isfinite([stamp, *twist]).all() or abs(twist[2]) > 0.28:
            return keep("MOTION_LIMIT")
        # Fast body sway may exceed 0.20 m/s for only one feedback tick.
        # Use the existing 50 mm association radius as a bound on *actual*
        # displacement. Never replace the measured sweep with an average speed.
        prev = self.pose30
        self.pose30 = None
        pos = np.asarray(diag.get("odom30", []), float)
        if pos.shape == (3,) and np.isfinite(pos).all():
            self.pose30 = (seq, stamp, pos)
        if np.hypot(*twist[:2]) > 0.20:
            if (
                diag.get("pose_model") != "ODOM_DELTA_ASSUMED"
                or prev is None
                or self.pose30 is None
                or seq != prev[0] + 1
                or not 0.04 <= stamp - prev[1] <= 0.165
            ):
                return keep("MOTION_LIMIT")
            delta = float(np.linalg.norm(pos[:2] - prev[2][:2]))
            if (
                delta > 0.05
                or abs(np.arctan2(np.sin(pos[2] - prev[2][2]), np.cos(pos[2] - prev[2][2]))) > 0.07
            ):
                return keep("MOTION_LIMIT")
            report["measured_step_m"] = round(delta, 5)
        # A delivered sequence number alone cannot detect repeated or missing
        # hardware scans. Check source time independently of the receive clock.
        ns = diag.get("scan_ns")
        if ns is not None:
            if not isinstance(ns, int) or ns <= 0:
                return keep("INVALID_CLOCK")
            if self.scan_ns is not None and not 40_000_000 <= ns - self.scan_ns <= 165_000_000:
                self.streaks.reset()
                report["scan_break"] = True
        elif self.scan_ns is not None:
            self.streaks.reset()
        self.scan_ns = ns
        p = np.asarray(diag["near18"], np.int64).reshape(-1, 11)
        if (
            len(p) != diag.get("near18_total")
            or (abs(p[:, :8]) > 4000).any()
            or (abs(p[:, 8:10]) > 24).any()
        ):
            return keep("INCOMPLETE")
        # Input is never extrapolated. This ROI has a complete extra ring in the export.
        # Only positive cells with complete neighbouring samples can be reconsidered.
        p = p[(p[:, 10] & 1) > 0]
        self.recent.observe(p, seq, stamp, ns)
        report["positive_input28"] = len(p)
        # Keep dense connected regions occupied, without letting a large
        # foreground object abort the review of unrelated cells elsewhere.
        if len(p) > 128:
            p = separate_dense(p, report, result)
        if len(p) == 0:
            self.streaks.update([], seq, stamp, twist)
            report["status"] = "OK" if report["immediate"] else "EMPTY"
            return result
        xy = p[:, 8:10]
        xyz = p[:, 3:6]
        h = p[:, 7]
        rgb = (p[:, 10] & 4) > 0
        hint = (p[:, 10] & 8) > 0
        gap = distances(bank, p[:, :3])
        # New live path provides the weak-return grid. Legacy replay without it stays conservative.
        resolved25 = screen(p, gap, floor, drops, weak, occupied, groups)
        # Require agreement with both independent near-field references. Only
        # declared low hints can be subtracted. No geometric blind cylinder.
        templ = hint & (gap <= 0.60) & ~rgb & (h >= 75) & (h < 300) & (abs(h - p[:, 6]) <= 15)
        trusted = np.zeros(len(p), bool)
        reasons = Counter()
        for i, j in np.unique(xy[templ], axis=0):
            if not (7 <= i <= 19 and abs(j) <= 5):
                continue
            a, b = MID + i, MID + j
            ground = floor[a - 1 : a + 2, b - 1 : b + 2]
            # Allow a narrow missing strip ONLY if ground is measured on both sides.
            across = ground[0].any() and ground[2].any() and ground[:, 0].any() and ground[:, 2].any()
            if ground.sum() >= FLOOR_MIN and (ground[1, 1] or across):
                trusted |= templ & (xy[:, 0] == i) & (xy[:, 1] == j)
            if i == 7 and ground.sum() >= 4:
                strips = floor[a : a + 3, b - 1 : b + 2].all(axis=0)
                trusted |= (
                    templ
                    & (xy[:, 0] == i)
                    & (xy[:, 1] == j)
                    & (h <= 90)
                    & (p[:, 6] <= 75)
                    & (h - p[:, 6] <= 15)
                    & (gap <= 1 / 3)
                    & (strips.sum() >= 2)
                )
        report["matched_points"] = int(trusted.sum())
        # The incoming mask is a proposal, not a confirmed obstacle.
        # Preserve the independent drop and positive vision guards.
        eligible = {}
        for i, j in np.unique(xy[(p[:, 10] & 16) > 0], axis=0).tolist():
            if not (7 <= i <= 19 and abs(j) <= 5):
                continue
            a, b = MID + i, MID + j
            if not occupied[a, b] or drops[a, b]:
                continue
            around = (abs(xy[:, 0] - i) <= 1) & (abs(xy[:, 1] - j) <= 1)
            ground = floor[a - 1 : a + 2, b - 1 : b + 2]
            drop_near = drops[a - 1 : a + 2, b - 1 : b + 2].any()
            assoc = diag.get("assoc20", {})
            if (
                not drop_near
                and (around & rgb).sum() == 1
                and around.sum() == 1
                and ground.all()
                and assoc.get("cell") == [i, j]
                and assoc.get("result") == "DEPTH_CONFLICT"
                and i >= 15
                and abs(j) <= 4
                and np.hypot(*twist[:2]) < 0.03
                and abs(twist[2]) < 0.05
            ):
                point = xyz[around][0]
                isolated = (np.linalg.norm(xyz[:, :2] - point[:2], axis=1) <= 100).sum() == 1
                if isolated and self.recent.isolated(point):
                    result[a, b] = False
                    reasons["ISOLATED_DEPTH_CONFLICT"] += 1
                    report["changed"].append([i, j, "ISOLATED_DEPTH_CONFLICT"])
                    assoc["decision"] = "ISOLATED_ONLY"
                    continue
            if (around & rgb).any() or drop_near:
                report["immediate"].append([i, j, "RGB_OR_DROP"])
                continue
            if (i, j) in resolved25:
                result[a, b] = False
                reasons[resolved25[i, j]] += 1
                report["changed"].append([i, j, resolved25[i, j]])
                continue
            if ground.sum() < FLOOR_MIN or around.sum() < 3 or around.sum() > 40:
                report["immediate"].append([i, j, "UNRESOLVED"])
                continue
            own = (xy[:, 0] == i) & (xy[:, 1] == j)
            eligible[i, j] = "REFERENCE" if trusted[own].all() else "SPARSE_3D"
        idx = np.flatnonzero(~trusted)
        clusters = []
        for group in components(groups(xyz[idx])):
            ids = idx[group]
            keys = set(map(tuple, xy[ids].tolist())) & set(eligible)
            if not keys:
                continue
            centre = np.median(np.c_[xyz[ids, :2], h[ids]], axis=0)
            clusters.append((ids, sorted(keys), centre))
        counts = self.streaks.update([c for _, _, c in clusters], seq, stamp, twist)
        pending = {}
        forced = {}
        confirmed = set()
        for (ids, keys, centre), count in zip(clusters, counts):
            pts = xyz[ids]
            matches = gap[ids]
            # One decision point for all positive, locally resolved LiDAR groups.
            # Risk is a separate collision veto. It cannot confer ten-frame confirmation.
            protect, detail = physical_risk(pts, p[ids, :3], h[ids], keys, matches, bank, twist, xyz[idx])
            if protect:
                forced.update({k: protect for k in keys})
            elif count >= CONFIRM_FRAMES:
                confirmed.update(keys)
            else:
                for key in keys:
                    pending[key] = max(count, pending.get(key, 0))
            report["clusters"].append(
                dict(
                    centre_mm=centre.round().astype(int).tolist(),
                    cells=keys,
                    points=len(ids),
                    floor_cells=[
                        int(floor[MID + i - 1 : MID + i + 2, MID + j - 1 : MID + j + 2].sum())
                        for i, j in keys
                    ],
                    threshold=CONFIRM_FRAMES if not protect else None,
                    decision="GUARD"
                    if protect
                    else ("CONFIRMED" if count >= CONFIRM_FRAMES else "PENDING"),
                    count=count,
                    protect=protect,
                    risk22=detail,
                )
            )
        for (i, j), reason in eligible.items():
            key = i, j
            if key in confirmed and key not in forced:
                report["confirmed"].append([i, j])
            if key in forced:
                report["immediate"].append([i, j, forced[key]])
            if key in forced or key in confirmed:
                continue
            if key in pending:
                report["pending"].append([i, j, pending[key]])
                reason = "PENDING"
            result[MID + i, MID + j] = False
            reasons[reason] += 1
            report["changed"].append([i, j, reason])
        allow = {
            tuple(k)
            for c in report["clusters"]
            if c["count"] >= CONFIRM_FRAMES and c["decision"] == "CONFIRMED"
            for k in c["cells"]
        }
        marked = {tuple(k) for k in report["confirmed"]}
        if not marked <= allow or any(result[MID + i, MID + j] for i, j, n in report["pending"]):
            raise ValueError("CONFIRMATION_INVARIANT")
        report.update(status="OK", reasons=dict(reasons))
        return result


def blocking_causes(audit, hits, drops):
    """Name only reasons associated with the cells that intersect this motion."""
    hits = set(map(tuple, hits))
    reasons = {label for i, j, label in audit.get("immediate", []) if (i, j) in hits}
    if hits.intersection(map(tuple, drops)):
        reasons.add("DROP")
    if hits.intersection(map(tuple, audit.get("confirmed", []))):
        reasons.add("CONFIRMED")
    if not reasons and hits:
        if audit.get("status") not in ("OK", "EMPTY"):
            reasons.add("KEEP_" + audit.get("status", "UNKNOWN"))
        elif any(i < 7 or i > 19 or abs(j) > 5 for i, j in hits):
            reasons.add("OUTSIDE_FRONT_REVIEW")
        else:
            reasons.add("UNRESOLVED")
    return "+".join(sorted(reasons)) if reasons else "FALLBACK"
