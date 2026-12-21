"""Read-only follow preview. Compare normal and candidate geometry on identical inputs."""

from collections import Counter

import numpy as np

from audit63 import decode, dense, sparse
from path6 import MID, Floor, N, counts, field, indices, nearest, occupancy
from study65 import (
    CAP,
    LIMIT,
    MEAN,
    SHAPE,
    _keys,
    box,
    decide65,
    density_veto,
    edge_columns,
)

# Upper cage returns recurring in separate R6.5 empty-scene frames. These are
# body-frame 5 mm indices, not physical dimensions or a height exclusion zone.
SPIKE = _keys(np.array([[0.380, 0.035, 0.075]]))[0]
TOP = _keys(np.array([[0.375, -0.035, 0.215], [0.375, -0.040, 0.215]]))


def details(xyz, height):
    """Use only observed, positive, raw points. No change when raw data is absent."""
    x, y, z = xyz.T
    near = (x > 0.36) & (x < 0.405) & (np.abs(y) < 0.07) & (height > 0.34) & (height < 0.55)
    ids = np.flatnonzero(near)
    keys = _keys(xyz[ids])
    tip_ids = ids[np.isin(keys, TOP) & (height[ids] >= 0.525)]
    # If other dense changes are present the old veto stays. A repeated
    # 11-count peak in exactly one known 5 mm bin needs an independent check.
    fixed = ids[keys == SPIKE]
    repeat = False
    if len(fixed) == 11:
        ii, jj = indices(x, y)
        col = (ii == MID + 8) & (jj == MID + 1) & (height >= 0.075)
        col[fixed] = False
        repeat = not density_veto(xyz[col])[8, 5]
    if len(tip_ids) > 3:
        tip_ids = tip_ids[:0]
    return repeat, tip_ids


def front_only(h):
    """Independent tall-obstacle probe. Not an input to clearance or motion."""
    slab = h[13:16, :9, 6:].sum(2)
    grid = np.zeros((N, N), np.float32)
    grid[MID + 13 : MID + 16, MID - 4 : MID + 5] = slab
    f = Floor(None)
    f.valid = True
    f.g = np.zeros_like(grid)
    f.d = field(occupancy(grid))
    return int(slab.sum()), f.choose(0.0, 0.0)[0]


def rules(parts, audit, detail):
    plane, h, u, ground, pre, fl = parts
    allow, meta = decide65(h, ground, plane)
    veto = dense(audit["veto65"], SHAPE[:2]).astype(bool)
    edge = dense(audit["edge65"], pre.shape)
    allowed_edge = edge_columns(edge, pre, fl, meta["edge_enabled"])
    top = dense(detail["top"], pre.shape) if detail else np.zeros_like(pre)
    active = meta["reference"] == "C" and meta["scores"]["anchor"] >= 0.94
    # A grid cell straddles the x=.36 body boundary. A surge inside that
    # rectangle used to restore even the otherwise ordinary exterior voxels.
    # Restrict the correction to a single high bin; bound the exterior with
    # extrema from R6.3/R6.4. All low, RGB and drop evidence remains intact.
    adjusted = False
    if active and not veto[7, 4]:
        mass = h[7, 4].sum()
        extras = np.maximum(h[7, 4] - CAP[7, 4], 0)
        if (
            CAP[7, 4, 9] < h[7, 4, 9] <= 1.04 * CAP[7, 4, 9]
            and 14 <= u[7, 4, 9] <= 51
            and 497 <= u[7, 4].sum() <= 660
            and mass <= LIMIT[7, 4]
            and extras.sum() == extras[9]
            and np.all(h[7, 4, :7] <= CAP[7, 4, :7])
        ):
            allow[7, 4, 7:] = CAP[7, 4, 7:] > 0
            adjusted = True
    recurrent = False
    if (
        active
        and detail
        and detail["repeat"] is True
        and veto[8, 5]
        and 0.90 <= h[8, 5, 5:].sum() / MEAN[8, 5, 5:].sum() <= 1.12
        and np.all(h[8, 5] <= CAP[8, 5])
        and h[8, 5].sum() <= LIMIT[8, 5]
    ):
        veto[8, 5] = False
        recurrent = True
    allow[veto] = False
    # Top points are outside the v1 histogram, so no point is removed twice.
    tip_area = np.zeros_like(pre, bool)
    if active and top.sum() <= 3:
        for i in (7, 8):
            if not veto[i, 3] and allow[i, 3, 10]:
                tip_area[MID + i, MID - 1] = True
    top = top * tip_area
    rest = pre - edge * allowed_edge - top
    rest[MID : MID + 22, MID - 4 : MID + 12] -= (u * allow).sum(2).astype(np.int32)
    if (rest < 0).any() or (edge > pre).any():
        raise ValueError("R6.6 复算点数异常")
    occ = occupancy(rest.astype(np.float32))
    # Preserve obstacles and the unmodified reachable distance. Prefer an
    # already feasible direct segment only if its end is limited by the sparse
    # band and the surrounding floor has been observed.
    soft = (pre == edge) & (edge > 0) & (edge <= 6) & (box(fl) == 9) & (box(pre) <= 12)
    band = np.zeros_like(occ)
    band[MID + 22, MID - 4 : MID + 5] = True
    corridor = np.s_[MID : MID + 23, MID - 11 : MID + 12]
    prefer = bool(
        active
        and meta["edge_enabled"]
        and (occ & soft & band).any()
        and not (occ & ~(soft & band))[corridor].any()
    )
    return (
        rest,
        occ,
        allow,
        top,
        dict(exterior=adjusted, repeated_peak=recurrent, tip_points=int(top.sum()), prefer_direct=prefer),
    )


def geometry(parts, audit, detail=None):
    _, occ, _, _, status = rules(parts, audit, detail)
    f = Floor(None)
    f.valid = True
    f.d = field(occ)
    f.g = field(parts[5])
    f.prefer_direct = status["prefer_direct"]
    return f, status


def update_preview(f):
    """Reapply the read-only candidate to a captured R6.5 Floor and check raw/grid parity."""
    if not f.valid:
        return
    audit = f.info["near_audit"]
    parts = decode(audit)
    x, y, h = f.cells
    pos, retained, drop, plane, data = f.capture_input
    a, b, c = plane
    # Match the exact reconstruction used by evidence64.
    ids = np.flatnonzero(pos & (x > 0.19) & (x < 1.14) & (np.abs(y) <= 0.31))
    xyz = np.column_stack([x[ids], y[ids], a * x[ids] + b * y[ids] + c + h[ids]]).astype(np.float32)
    repeat, kt = details(xyz, h[ids])
    tip = ids[kt]
    detail = {"repeat": bool(repeat), "top": sparse(counts(x[tip], y[tip]))}
    audit["detail66"] = detail
    grid, occ, allowed, top, summary = rules(parts, audit, detail)
    # The only additionally removable bins lie inside the 54 cm software
    # projection threshold. Never alter real projected RGB hits or drop points.
    src, uv, hit = data
    keep = retained.copy()
    may = np.flatnonzero(pos & (x > 0.36) & (x <= 0.425) & (np.abs(y) < 0.08) & (h >= 0.075) & (h < 0.525))
    i, j = indices(x[may], y[may])
    k = np.rint(h[may] / 0.05).astype(int)
    keep[may[allowed[i - MID, j - MID + 4, k]]] = False
    if len(tip):
        keep[tip[top[indices(x[tip], y[tip])] > 0]] = False
    keep[src[hit & pos[src]]] = True
    actual = counts(x[keep | drop], y[keep | drop])
    if not np.array_equal(actual, grid):
        raise RuntimeError("R6.6 点与栅格不一致，已终止预演")
    from camera62 import overlay_points

    f.packet68 = (parts, grid, occ, allowed)
    f.prefer_direct = summary["prefer_direct"]
    f.near_map = (f.near_map[0], occ)
    f.capture_input = (pos, keep, drop, plane, data)
    f.overlay = overlay_points(data, x, y, occ, indices)
    f.d = field(occ)
    dist, xy = nearest(occ)
    e = f.info["echo"]
    summary["r65_blocked"] = e["after_blocked"]
    summary["r65_m"] = e["after_m"]
    summary["r65_xy"] = e["after_xy"]
    e.update(after_m=dist, after_xy=xy, after_blocked=bool(f.d[MID, MID] < 0.54))
    e["removed"] = int((pos & ~keep).sum())
    e["proposed"] = e["removed"] + f.info["rgb"]["kept_by_rgb"]
    if "proposed_by_zone" in e:
        e["proposed_by_zone"]["r66_extra"] = int((retained & ~keep).sum())
    f.info.update(
        preview66=summary, occupied_cells=int(occ.sum()), closest_m=round(min(3.0, float(f.d[MID, MID])), 3)
    )


def compare(rows):
    results = Counter()
    high = Counter()
    totals = []
    for r in rows:
        aud = r["path"].get("near_audit")
        if not aud or "edge65" not in aud:
            continue
        parts = decode(aud)
        f, info = geometry(parts, aud, aud.get("detail66"))
        route = f.choose(0.0, 0.0)[0]
        results[route] += 1
        total, isolated = front_only(parts[1])
        high[isolated] += 1
        totals.append(total)
        if "detail66" in aud and bool(f.d[MID, MID] < 0.54) != r["path"]["echo"]["after_blocked"]:
            raise ValueError("R6.6 现场近身判定和复算不一致")
    if totals:
        print("R6.6 正前方几何复算", dict(results))
        print(
            "仅保留前方 65~75 cm 的高位格，假定地面完整", dict(high), "每帧点数范围", min(totals), max(totals)
        )
    return results
