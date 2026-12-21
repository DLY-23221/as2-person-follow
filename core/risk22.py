"""Danger evidence independent of ten-frame occupancy. All distances here are mm."""

import numpy as np


def rim(q):
    # A local, well sampled transverse ledge. No counting duplicated returns.
    for x, y, z in q:
        sub = q[(abs(q[:, 0] - x) <= 6) & (abs(q[:, 2] - z) <= 6)]
        left = sub[:, 1] - y
        a = sub[(left >= 10) & (left <= 25)]
        b = sub[(left <= -10) & (left >= -25)]
        for end in a:
            for start in b:
                if end[1] - start[1] < 30:
                    continue
                # Sparse triplets require a common depth and level across
                # both ends, not just a match to the middle sample.
                edge = np.array([start, [x, y, z], end])
                if np.ptp(edge[:, 0]) <= 5 and np.ptp(edge[:, 2]) <= 5:
                    return True
                # Extended edges may be noisy. Require additional coverage.
                if len(sub) >= 5 and np.ptp(sub[:, 1]) >= 50:
                    return True
    return False


def steep(q):
    # A pole or wall must show several elevations within a narrow column.
    if np.ptp(q[:, 2]) < 55:
        return False
    for x, y, z in q:
        sub = q[(abs(q[:, 0] - x) <= 8) & (abs(q[:, 1] - y) <= 8), 2]
        if np.ptp(sub) < 55:
            continue
        levels = []
        for v in np.sort(sub):
            if not levels or v - levels[-1] >= 10:
                levels.append(v)
        if len(levels) >= 4 and np.max(np.diff(levels)) <= 38:
            return True
    return False


def physical_risk(q, raw, h, keys, dist, bank, twist, context):
    # Points already passed three-dimensional connectivity, floor, coverage,
    # mask and drop checks. Neither edge-like scatter nor novelty suffices.
    close = min(i for i, j in keys) <= 12
    near_ref = False
    if close and getattr(bank, "xyz_trees", None):
        xyz = np.maximum(*(tree.query(raw, distance_upper_bound=18.001)[0] for tree in bank.xyz_trees))
        near_ref = bool(np.isfinite(xyz).all())
    small = np.ptp(q[:, 0]) <= 95 and np.ptp(q[:, 1]) <= 100
    low = bool(small and h.max() <= 235 and np.ptp(h) <= 60)
    # At head height require both measured empty references for EVERY return.
    # The template only permits delayed confirmation, never automatic deletion.
    head = bool(
        near_ref
        and q[:, 0].min() >= 360
        and q[:, 0].max() <= 480
        and abs(q[:, 1]).max() <= 100
        and h.min() >= 330
        and h.max() <= 460
        and np.ptp(h) <= 75
        and np.ptp(q[:, 0]) <= 45
        and np.ptp(q[:, 1]) <= 45
    )
    familiar = bool(near_ref or (np.sum(dist <= 0.75) >= 2 and dist.max() < 1.6))
    moving = bool(np.hypot(*twist[:2]) > 0.03 or abs(twist[2]) > 0.05)
    # A stationary body can have isolated returns just behind an already
    # observed closer head surface. Require agreement in BOTH empty scans,
    # sub-degree direction, tight height and local range. Do not mask a volume.
    ray = False
    if (
        not moving
        and close
        and small
        and h.min() >= 330
        and h.max() <= 440
        and np.ptp(h) <= 45
        and abs(q[:, 1]).max() <= 100
        and getattr(bank, "head_rays", None)
    ):
        from depth43 import TL

        vec = raw - TL * 1000
        radius = np.linalg.norm(vec, axis=1)
        if radius.min() >= 136 and radius.max() <= 210:
            delta = np.maximum(*(tr.query(vec / radius[:, None])[0] for tr in bank.head_rays))
            ray = bool((delta <= np.radians(0.75)).mean() >= 0.80)
    detail = dict(
        low=low, head_reference=head, head_rays=ray, close=close, dual_ref_18mm=near_ref, moving=moving
    )
    if steep(q):
        return "UPRIGHT", detail
    if not head and rim(q) and not (h.max() <= 100 and dist.max() <= 0.75):
        return "LEDGE", detail
    # Retain an extended, coherent sloping support. Irregular patches with
    # several coincident samples at an edge are not a surface.
    # Very close samples do not count as *independent* group members.
    # They can still corroborate the geometry of an already connected edge.
    support = context[
        (abs(context[:, 0] - np.median(q[:, 0])) <= 5)
        & (abs(context[:, 1] - np.median(q[:, 1])) <= 55)
        & (abs(context[:, 2] - np.median(q[:, 2])) <= 48)
    ]
    if len(support) >= 6 and np.ptp(support[:, 2]) >= 35 and np.ptp(support[:, 1]) >= 34:
        y = support[:, 1].astype(float)
        z = support[:, 2].astype(float)
        line = (y - y.mean()) @ (z - z.mean()) / ((y - y.mean()) @ (y - y.mean()))
        if (
            np.max(np.abs(z - z.mean() - line * (y - y.mean()))) <= 4
            and np.diff(np.sort(y)).max() <= 25
            and len(np.unique((y - y.min()) // 5)) >= 5
        ):
            return "SLOPED_EDGE", detail
    # A step cannot turn the same familiar low cluster into an instant
    # collision. Keep it in the existing motion-compensated 10-scan tracker.
    detail["familiar"] = familiar
    detail["low_reference_review29"] = bool(close and low and familiar)
    if close and not head and not ray and not (low and familiar):
        return "NEAR_RISK", detail
    if not small or np.ptp(h) > 100:
        return "EXTENDED_SURFACE", detail
    return None, detail
