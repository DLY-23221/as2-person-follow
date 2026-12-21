"""A 2D mask overlap is not evidence that the return belongs to the tracked person."""

import numpy as np
from camera62 import pixels
from ground21 import FLOOR_MIN
from person6 import observation


def association(diag, row, target=None, segments=None, *, recorded=False):
    """Only investigate a single projected near return. Never change the target estimate.
    Recorded reports have class counts and boxes instead of full masks.
    """
    if not row or diag.get("near18_truncated", True):
        return
    p = np.asarray(diag.get("near18", []), np.int64).reshape(-1, 11)
    hits = p[(p[:, 10] & 21) == 21]
    if len(hits) != 1:
        return
    h = hits[0]
    x, y, hgt = h[[3, 4, 7]] * 0.001
    idx, uv = pixels(np.array([x]), np.array([y]), np.array([hgt]), diag["plane"])
    if len(idx) != 1:
        return
    u, v = map(int, uv[0])
    dist = float(np.hypot(x, y))
    note = diag["assoc20"] = dict(
        result="UNVERIFIED",
        cell=h[8:10].tolist(),
        uv=[u, v],
        return_m=round(dist, 4),
        target_m=row.get("range_m"),
        source="REPORT" if recorded else "CURRENT_MASK",
    )
    if (
        observation(row) != "OK"
        or row["support"] < 100
        or row["xy_disagreement_m"] > 0.10
        or row["conf"] < 0.70
    ):
        return
    tid = row["target_id"]
    left, top, right, bottom = row["box"]
    if not (left + 5 <= u < right - 5 and top + 5 <= v < bottom - 5):
        return
    if any(
        a <= u < b and c <= v < d
        for item in (row.get("overlap_review") or {}).get("raw", [])
        if item.get("track_id") != tid
        for a, c, b, d in [item["box"]]
    ):
        return
    if recorded:
        evidence = row.get("rgb18", {})
        if (
            evidence.get("points") != 1
            or evidence.get("labels") != {"person": 1}
            or list(row.get("sweep17", {}).get("hits", [])) != [note["cell"]]
        ):
            return
    elif (
        target is None
        or target.tid != tid
        or target.mask is None
        or not target.mask[v, u]
        or [label for label, m in (segments or []) if m[v, u]] != ["person"]
    ):
        return
    # Use raw current-frame depth estimates as well as the track's smoothed range.
    # These are two projections of ONE sensor. They are not independent sensors.
    depth = float(row["range_m"])
    for key in ("CAD_Z90", "X_TEST"):
        q = row.get(key) or {}
        if (
            q.get("status") != "OK"
            or q.get("support", 0) < 100
            or q.get("largest_fraction", 0) < 0.80
            or not np.isfinite(q.get("range_m", np.nan))
            or abs(q["range_m"] - depth) > 0.15
        ):
            return
    note["delta_m"] = round(depth - dist, 4)
    note["support"] = int(row["support"])
    note["result"] = "DEPTH_CONFLICT" if depth - dist >= 0.80 else "KEEP_OVERLAP"


def low_patch(q, heights, gaps, keys, floor, mid):
    """Small, low and partly reference-supported. Keep clear edges, posts and walls."""
    # Query is bounded at 2.0. A missing neighbour has distance +inf,
    # which is undefined during linear quantile interpolation.
    if np.isnan(gaps).any():
        return False
    gaps = np.minimum(gaps, 2.0)
    if (
        min(k[0] for k in keys) < 14
        or (len(q) > 10 and np.quantile(gaps, 0.85) > 0.60)
        or heights.max() > 145
        or np.ptp(heights) > 50
        or np.ptp(q[:, :2], axis=0).max() > 60
        or gaps.min() > 0.60
        or (np.quantile(gaps, 0.85) > 1.5 and np.median(gaps) > 0.6)
    ):
        return False
    if not all(
        floor[mid + i - 1 : mid + i + 2, mid + j - 1 : mid + j + 2].sum() >= FLOOR_MIN for i, j in keys
    ):
        return False
    # Within the existing 10 cm low-relief band, an entire patch that
    # matches both empty-ground references is still a candidate, not a veto.
    if heights.max() <= 100 and gaps.max() <= 0.75:
        return True
    # Repeated samples along a transverse edge at similar height and depth
    # remain immediate protection. A gap without intervening points is not an edge.
    for x, y, z in q:
        a = q[(np.abs(q[:, 0] - x) <= 6) & (np.abs(q[:, 2] - z) <= 6), 1] - y
        if len(a) and ((a >= 10) & (a <= 25)).any() and ((a <= -10) & (a >= -25)).any() and np.ptp(a) >= 30:
            return False
    return True


class Recent:
    """Remember prior near points before any suppression. Missing scans cancel eligibility."""

    def __init__(self):
        self.frames = []

    def observe(self, p, n, t, ns):
        if self.frames:
            i, prev, src, _ = self.frames[-1]
            if (
                n != i + 1
                or not 0.04 <= t - prev <= 0.165
                or not ns
                or not src
                or not 40_000_000 <= ns - src <= 165_000_000
            ):
                self.frames.clear()
        self.frames.append((n, t, ns, p[:, 3:6].copy()))
        self.frames = self.frames[-4:]

    def isolated(self, q):
        return len(self.frames) == 4 and all(
            not (np.linalg.norm(a - q[:3], axis=1) <= 140).any() for _, _, _, a in self.frames[:-1]
        )
