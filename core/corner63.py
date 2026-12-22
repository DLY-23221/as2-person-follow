"""Paired range slopes using original laser rows or approximate legacy angles.
The finite-wall check returns overhanging measurements for reclustering.
"""
import numpy as np
from scipy.spatial import cKDTree
from path6 import ROT32, TL32
from geometry42 import MIN_SUPPORT, _verified_corner


def paired_slopes(points=None, *, angles=None):
    if angles is None:
        xyz = points[:, :3] - 1000 * TL32
        x, y, z = (xyz @ ROT32.T).T
        elevation = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
        azimuth = np.rad2deg(np.arctan2(y, x))
        distance = np.linalg.norm(xyz, axis=1)
        index = np.argsort(elevation)
        ring = np.empty(len(points), int)
        ring[index] = np.r_[0, np.cumsum(np.diff(elevation[index]) > .35)]
    else:
        elevation, azimuth, distance, ring = angles
    order = np.lexsort((distance, azimuth, ring))
    a, r, k = azimuth[order], distance[order], ring[order]
    gap = np.flatnonzero((k[:-1] == k[1:]) & (np.diff(a) > 4) & (np.diff(a) < 22)
                         & (r[:-1] < 500) & (r[1:] < 500))
    seed = np.zeros(len(ring), bool)
    if len(gap) < 3:
        return seed

    def slope(start, step):
        # Walk away from each side of the angular gap. A single range
        # discontinuity without intermediate measurements is not a slope.
        ids = (start[:, None] + step * np.arange(18)).clip(0, len(a)-1)
        local = (k[ids] == k[start, None]) & (abs(a[ids]-a[start, None]) <= 6)
        delta = r[ids] - r[start, None]
        valid = ((local & (delta >= 120)).any(axis=1)
                 & (local & (delta > 30) & (delta < 120)).any(axis=1))
        values = np.pad(np.where(local, delta, 0), ((0,0),(0,4)), mode="edge")
        ahead = np.maximum.reduce([values[:,i:i+ids.shape[1]] for i in range(1,5)])
        return valid, ids, local & (ahead - delta > 35)

    left = slope(gap, -1)
    right = slope(gap+1, 1)
    pair = left[0] & right[0]
    if pair.sum() < 3:
        return seed
    mid = .5 * (a[gap] + a[gap+1])
    aligned = abs(mid - np.median(mid[pair])) < 4
    if len(np.unique(k[gap[aligned & pair]])) < 3:
        return seed
    for valid, ids, local in (left, right):
        seed[order[ids[(aligned & valid)[:, None] & local]]] = True
    # Permit small scan-to-scan angular jitter. A real foreground surface
    # at a different range in the same direction must not inherit the label.
    rays = np.column_stack((elevation, azimuth, distance / 50.))
    nearby = distance < 650
    matched = np.zeros(len(distance), bool)
    matched[nearby] = cKDTree(rays[seed]).query(rays[nearby], distance_upper_bound=1.7)[0] < 1.7
    # Preserve contiguous samples with consistent range, including narrow rails.
    close = (np.diff(k) == 0) & (np.diff(a) < 1.2) & (abs(np.diff(r)) <= 10)
    plateau = np.flatnonzero(close[:-1] & close[1:])
    for step in (0,1,2):
        matched[order[plateau+step]] = False
    return matched


def review(faces, rest, frame):
    """Return out-of-segment points for independent clustering, never erase."""
    log = dict(outside=0, paired=0)
    fitted, remaining = [], [rest]
    outside = 0
    for wall,meta in faces:
        ends = np.asarray(meta["ends_mm"])[:,:2]
        arm = ends[1]-ends[0]
        length = np.linalg.norm(arm)
        if length < 1:
            return faces,rest,log
        along = (wall[:,:2]-ends[0]) @ arm / length
        keep = (along>=-60.) & (along<=length+60.)
        if keep.sum()<MIN_SUPPORT:
            return faces,rest,log
        outside += int((~keep).sum())
        remaining.append(wall[~keep])
        fitted.append((wall[keep],dict(meta,support=int(keep.sum()))))
    if not _verified_corner(fitted,sum(len(w) for w,_ in faces),frame):
        return faces,rest,log
    log["outside"] = outside
    return fitted,np.vstack(remaining),log
