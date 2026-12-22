"""Experimental terrain model. Used only for numerical comparisons."""

from __future__ import annotations
import numpy as np
import cv2
from path6 import Floor, floor_plane
from stability68 import PLANE
from study65 import CAP
from camera62 import pixels
from preview66 import update_preview
from temporal69 import capture
from motion612 import rotation


def relief(x, y, h, plane, segments, limit):
    """Accept a short, measured continuous ramp connecting to floor at BOTH ends."""
    changes = np.zeros(len(h), bool)
    if limit <= 0.05 or segments is None:
        return changes
    if limit > 0.100001:
        raise ValueError("RELIEF_OUT_OF_TEST_RANGE")
    step = 0.08
    n = 66
    valid = (abs(x) < 2.55) & (abs(y) < 2.55) & (h > -0.8) & (h < 0.9)
    i, j = (np.rint(v[valid] / step).astype(int) + n // 2 for v in (x, y))
    keys = i * n + j
    heights = h[valid]
    low = np.full(n * n, 2.0, np.float32)
    high = np.full(n * n, -2.0, np.float32)
    np.minimum.at(low, keys, heights)
    np.maximum.at(high, keys, heights)
    count = np.bincount(keys, minlength=n * n)
    mean = (np.bincount(keys, weights=heights, minlength=n * n) / np.maximum(1, count)).reshape(n, n)
    ok = ((count >= 3) & (high - low <= 0.038) & (low >= -limit) & (high <= limit)).reshape(n, n)
    # Preserve RGB-associated cells plus immediate neighbours.
    if segments:
        mask = np.zeros((n, n), np.uint8)
        region = np.flatnonzero(valid)
        near = region[(x[region] > 0.54) & (x[region] < 2.1) & (abs(y[region]) < 1.2)]
        ids, uv = pixels(x[near], y[near], h[near], plane)
        items = near[ids]
        if len(items):
            for _, seg in segments:
                hit = items[seg[uv[:, 1], uv[:, 0]] > 0]
                mask[tuple(np.rint(q[hit] / step).astype(int) + n // 2 for q in (x, y))] = 1
        ok &= cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0
    # Neighbours must also be observed, with no vertical face.
    good = (
        cv2.boxFilter(ok.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) == 9
    )
    for axis in (0, 1):
        for sign in (-1, 1):
            good &= abs(mean - np.roll(mean, sign, axis=axis)) <= 0.032
    # Require a continuous width of at least three cells to both patches of floor.
    supported = ok.copy()
    for sign in (-1, 1):
        path = ok.copy()
        connected = np.zeros_like(ok)
        previous = mean
        for k in range(1, 8):
            nxt = np.roll(mean, k * sign, axis=0)
            src = np.roll(ok, k * sign, axis=0)
            if sign == 1:
                src[:k] = False
            else:
                src[-k:] = False
            path &= src & (abs(nxt - previous) <= 0.032)
            connected |= path & (abs(nxt) <= 0.04)
            previous = nxt
        supported &= connected
    good &= supported & np.roll(supported, 1, axis=1) & np.roll(supported, -1, axis=1)
    region = np.flatnonzero(valid)
    use = region[good[i, j]]
    changes[use] = (
        (x[use] >= 0.60)
        & (x[use] <= 1.95)
        & (abs(y[use]) < 0.85)
        & (abs(h[use]) > 0.05)
        & (abs(h[use]) <= limit)
    )
    return changes


def finite_local(p):
    # Keep the same float64 comparison limits. NaN and both infinities fail.
    x, y, z = np.asarray(p, dtype=np.float64).T
    return (np.abs(x) < 2.61) & (np.abs(y) < 2.61) & (np.abs(z) < 1.60)


def finish(points, plane, num, segments, heights=None):
    x, y, z = points.T
    a, b, c = plane
    h = z - (a * x + b * y + c) if heights is None else heights
    f = Floor(None, segments, capture_stats=True, study=True)
    f.build(x, y, h, tuple(plane), num, np.zeros(len(x), bool))
    update_preview(f)
    capture(f)
    return f


def basic(p, seg):
    p = p[finite_local(p)]
    fit = floor_plane(*p.T)
    if fit is None:
        raise ValueError("NO_FLOOR")
    return finish(p, *fit, seg)


def signature(xyz):
    # Only original high returns in historically supported cells enter the
    # body-fixed hypothesis. Never remove an entire rectangular volume.
    x, y, z = xyz.T
    h = z - x * PLANE[0] - y * PLANE[1] - PLANE[2]
    near = (x >= 0.325) & (x < 0.475) & (abs(y) < 0.12) & (h >= 0.135) & (h < 0.525)
    idx = np.flatnonzero(near)
    i, j, k = (np.rint(q[idx] / 0.05).astype(int) for q in (x, y, h))
    col = k < CAP.shape[2]
    near[idx] = False
    near[idx[col]] = CAP[i[col], j[col] + 4, k[col]] > 0
    return near


def slope(angles):
    normal = rotation(angles)[2]
    return -normal[:2] / normal[2]


def candidate(raw, corrected, end_angles, anchor, seg, limit):
    good = finite_local(raw) & finite_local(corrected)
    raw = raw[good]
    p = corrected[good].copy()
    own = signature(raw)
    # Points on a rigid installation already have the correct body
    # coordinates and must not follow the motion of the outside world.
    p[own] = raw[own]
    fit = floor_plane(*p.T)
    if fit is None:
        raise ValueError("NO_DYNAMIC_FLOOR")
    current, num = fit
    tilt_ref, plane_ref = anchor
    expected = plane_ref[:2] + slope(end_angles) - slope(tilt_ref)
    disagree = float(np.linalg.norm(current[:2] - expected))
    if disagree > 0.052 or abs(current[2] - plane_ref[2]) > 0.09 or num < 60:
        raise ValueError("PLANE_IMU_DISAGREE")
    x, y, z = p.T
    measured = z - (x * current[0] + y * current[1] + current[2])
    h = measured.copy()
    h[own] = z[own] - (x[own] * PLANE[0] + y[own] * PLANE[1] + PLANE[2])
    # Template evaluation uses the stationary coordinate convention. Ground
    # residuals are measured against the observed plane, never an IMU guess.
    patch = relief(x, y, measured, current, seg, limit)
    # Self-echoes never count as terrain corrections.
    patch &= ~own
    base = finish(p, PLANE, num, seg, h)
    if np.any(patch):
        adjusted = h.copy()
        adjusted[patch] = 0.0
        trial = finish(p, PLANE, num, seg, adjusted)
    else:
        trial = base
    return (
        base,
        trial,
        dict(
            plane=current.tolist(),
            imu_slope_error=round(disagree, 5),
            body_fixed_samples=int(own.sum()),
            relief_points=int(patch.sum()),
            changed_high=int((patch & (measured >= 0.075)).sum()),
            changed_low=int((patch & (measured < -0.09)).sum()),
            z_residual_cm=round(100 * float(current[2] - plane_ref[2]), 3),
            correction_p95_mm=round(float(np.percentile(np.linalg.norm(p - raw, axis=1), 95)) * 1e3, 3),
        ),
    )
