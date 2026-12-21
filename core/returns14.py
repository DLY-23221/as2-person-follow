"""Counterfactual masks on recorded AS2 scans only. No motion or sensor interfaces."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from stability68 import PLANE
from path6 import TL32, MID, CELL, Floor, indices, field, counts, occupancy
from route610 import RouteFloor, Reference
from study65 import box


def fixed_height(raw):
    return raw[:, 2] - raw[:, :2] @ PLANE[:2] - PLANE[2]


def regions(raw, h=None):
    x, y, _ = raw.T
    if h is None:
        h = fixed_height(raw)
    near = (x >= 0.315) & (x < 0.54) & (abs(y) <= 0.18) & (h >= 0.03) & (h < 0.55)
    near |= (x > 0.21) & (x < 0.48) & (abs(y) < 0.27) & (h > 0.235) & (h < 0.55)
    low = (x >= 0.54) & (x < 1.13) & (abs(y) < 0.24) & (h >= 0.03) & (h < 0.22)
    low |= (x >= 0.54) & (x < 0.62) & (abs(y) < 0.18) & (h >= 0.22) & (h < 0.30)
    return near, low


def features(xyz):
    # XYZ bounds radial error, unit direction further constrains the laser ray.
    delta = xyz - TL32
    radius = np.linalg.norm(delta, axis=1)
    u = delta / np.maximum(1e-8, radius[:, None])
    return np.column_stack([xyz / 0.018, u / np.radians(1.5)])


def keys(p):
    # Non-overlapping signed 2 cm bins for the bounded near sensor region.
    v = np.floor(p / 0.02).astype(np.int64)
    return (v[:, 0] * 128 + v[:, 1]) * 128 + v[:, 2]


def reduce_cloud(p):
    p = p[np.isfinite(p).all(1)]
    head, low = regions(p)
    return p[head | low]


def compact(p):
    return np.unique(np.rint(p * 2000).astype(np.int16), axis=0)


class Bank:
    def __init__(self, frames):
        if len(frames) < 2:
            raise ValueError("需要两组独立参考")
        self.count = len(frames)
        self.trees = []
        self.tables = []
        self.maximum = {}
        small = []
        for frame in frames:
            p = reduce_cloud(frame)
            small.append(compact(p))
            k, n = np.unique(keys(p), return_counts=True)
            for key, num in zip(k.tolist(), n.tolist()):
                self.maximum[key] = max(self.maximum.get(key, 0), num)
        with np.load(Path(__file__).with_name("local_refs.npz"), allow_pickle=False) as ref:
            for g, name in enumerate(["r610", "r611"]):
                # Keep spatial neighbours only when supported by BOTH banks.
                points = np.unique(np.vstack([ref[name], *small[g::2]]), axis=0)
                self.tables.append(points)
                self.trees.append(cKDTree(features(points.astype(float) * 0.0005)))
        self.k = np.array(sorted(self.maximum), dtype=np.int64)
        self.cap = np.array([self.maximum[k] for k in self.k], dtype=np.int32)
        if not len(self.k):
            raise ValueError("静止参考没有近场回波")

    def match(self, p):
        feat = features(p.astype(float))
        dist = np.maximum(
            *(tree.query(feat, distance_upper_bound=1.000001, workers=4)[0] for tree in self.trees)
        )
        return dist <= 1

    def excessive(self, raw):
        return self.excessive_nearby(reduce_cloud(raw))

    def excessive_nearby(self, nearby):
        k, n = np.unique(keys(nearby), return_counts=True)
        i = np.minimum(np.searchsorted(self.k, k), len(self.k) - 1)
        m = np.where(self.k[i] == k, self.cap[i], 0)
        return k[n > m + np.ceil(3 * np.sqrt(m + 1)) + 3]


def marks(bank, raw, xyz, h, candidates, rgb, ground):
    # raw and xyz are the exact same source indices. Match BEFORE odometry
    # compensation, then transfer the labels to the compensated grid.
    near, low = regions(raw)
    x, y, _ = xyz.T
    raw_h = fixed_height(raw)
    in_front = (x >= 0.14) & (x < 1.20) & (abs(y) < 0.29)
    elig = candidates & (near | low) & in_front & ~rgb
    elig &= (h >= 0.075) & (h <= 0.57)
    elig &= near | ((h <= 0.27) & (raw_h < 0.30) & (abs(y) < 0.27))
    anchor = near & (raw_h > 0.24) & (raw[:, 0] > 0.36) & (np.abs(raw[:, 1]) < 0.10)
    idx = np.flatnonzero(elig | anchor)
    m = np.zeros(len(raw), bool)
    m[idx] = bank.match(raw[idx])
    support = int(anchor.sum())
    ratio = int((anchor & m).sum()) / max(1, support)
    ok = support >= 120 and ratio >= 0.80
    excess = bank.excessive(raw)
    hot = np.zeros(len(raw), bool)
    hot[idx] = np.isin(keys(raw[idx]), excess)
    active = m & elig & ~hot & ok
    a = active & near
    b = np.zeros_like(a)
    ix = np.flatnonzero(active & low)
    ii, jj = indices(x[ix], y[ix])
    neighbours = box(ground)
    # Do not invent floor underneath a potential real object.
    surrounded = (ground[ii - 1, jj] & ground[ii + 1, jj]) | (ground[ii, jj - 1] & ground[ii, jj + 1])
    supported = (neighbours[ii, jj] >= 5) & (ground[ii, jj] | surrounded)
    b[ix[supported]] = True
    meta = dict(
        anchor_n=support,
        anchor_match=round(ratio, 5),
        registered=bool(ok),
        over_density=int((hot & elig).sum()),
        head=int(a.sum()),
        lower=int(b.sum()),
        no_ground=int((~supported).sum()),
        rgb_kept=int((rgb & candidates).sum()),
        head_eligible=int((near & elig).sum()),
        lower_eligible=int((low & elig).sum()),
    )
    return a, b, meta


def filter_grid(x, y, retained, drop, rgb, remove, current):
    # A change must be justified by positive matching points in the exact
    # cell. Preserve drops, mask hits, and all unreviewed occupied cells.
    use = remove & retained & ~drop & ~rgb
    left = (retained & ~use) | drop
    residual = counts(x[left], y[left])
    reviewed = counts(x[use], y[use]) > 0
    protect = drop | rgb
    guard = counts(x[protect], y[protect]) > 0
    new = current & ((~reviewed) | occupancy(residual) | guard)
    if np.any(new & ~current) or np.any(current & guard & ~new):
        raise AssertionError("受保护占用格发生变化")
    return new


class Planner:
    def __init__(self):
        self.reference = Reference()

    def step(self, base, mask):
        alt = Floor(None)
        alt.d = field(mask)
        alt.g = base.g
        alt.valid = True
        alt.prefer_direct = getattr(base, "prefer_direct", False)
        self.reference.info = {}
        stable = RouteFloor(alt, self.reference, base)
        route, angle, reach = stable.choose(0.0, 0.0, True)
        ij = np.argwhere(mask) - MID
        front = ij[(ij[:, 0] >= 0) & (ij[:, 0] <= 24) & (abs(ij[:, 1]) <= 12)]
        order = np.argsort((front**2).sum(1))
        return dict(
            route=route,
            heading_deg=round(float(np.degrees(angle)), 2),
            reach_m=round(float(reach), 3),
            near_m=round(min(4.0, float(alt.d[MID, MID])), 3),
            xy=(front[order[:16]] * CELL).round(3).tolist(),
            raw_only=False,
        )


def split(bank, raw, base, current):
    x, y, h = base.cells
    if len(raw) != len(x):
        raise ValueError("点云源索引不一致")
    xyz = np.column_stack([x, y, h + PLANE[0] * x + PLANE[1] * y + PLANE[2]])
    positive, retained, drop, _, (ids, _, hits) = base.capture_input
    rgb = np.zeros(len(raw), bool)
    rgb[ids[hits]] = True
    near, low, info = marks(bank, raw, xyz, h, positive, rgb, base.g == 0)
    f = filter_grid(x, y, retained, drop, rgb, near, current)
    g = filter_grid(x, y, retained, drop, rgb, near | low, current)
    if (g & ~f).any():
        raise AssertionError("嵌套比较出现新增格")
    info.update(
        head_cells=int((current & ~f).sum()),
        extra_cells=int((f & ~g).sum()),
        kept_drop_cells=int((g & (counts(x[drop], y[drop]) > 0)).sum()),
    )
    return f, g, info, (positive, retained, drop, rgb, near, low)
