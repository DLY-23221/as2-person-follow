"""Two input paths: raw CDR processing, and a narrower audit on already deskewed R6.14 data."""

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from models14 import fixed, moving_parts
from returns14 import keys, features, regions, fixed_height
from stability68 import PLANE
from path6 import counts, indices, floor_plane, N, MID, CELL, occupancy
from camera62 import pixels
from motion612 import deskew
from terrain612 import finite_local, relief, slope
from study65 import box

I, J = np.indices((N, N)) - MID
AUDIT = (I >= 3) & (I <= 24) & (abs(J) <= 10)
# Height above the fitted ground plane. Compare before mm quantization.
POSITIVE_MIN = 0.20
RGB_BRAKE_MIN = 0.075


def positive_candidates(h, visible, protected, minimum=POSITIVE_MIN):
    in_view = visible & (h <= 0.84)
    ordinary = in_view & (h >= minimum)
    # Low RGB-associated returns are exported for display only.
    rgb_only = in_view & protected & (h >= RGB_BRAKE_MIN) & (h < minimum)
    return ordinary, rgb_only


OLD_CIRCLE = I**2 + J**2 < (0.54 / CELL) ** 2


class FixedSupport:
    def __init__(self):
        with np.load(Path(__file__).with_name("fixed15.npz"), allow_pickle=False) as ref:
            self.trees = [cKDTree(features(ref[k] / 1000.0)) for k in ("a", "b")]

    def match(self, raw):
        feat = features(raw)
        return (
            np.maximum(*(tree.query(feat, distance_upper_bound=1.000001)[0] for tree in self.trees)) <= 1.0
        )


def overlap(raw, seg, mask):
    out = np.zeros(len(raw), bool)
    if not seg:
        return out
    idx = np.flatnonzero(mask & (raw[:, 0] > 0.539) & (raw[:, 0] < 1.60) & (abs(raw[:, 1]) <= 0.54))
    if idx.size:
        p = raw[idx]
        ids, uv = pixels(p[:, 0], p[:, 1], fixed_height(p), PLANE)
        for _, img in seg:
            out[idx[ids]] |= img[uv[:, 1], uv[:, 0]] > 0
    return out


def object_edges(raw, h, bank):
    """Retain low object edges even when individual points loosely match the bank.
    Look for transverse rims and upright edges in raw xyz. No motion compensation,
    attitude inference or grid cell exemption here. Only veto template removal.
    """
    keep = np.zeros(len(raw), bool)
    x, y, _ = raw.T
    idx = np.flatnonzero((x > 0.36) & (x <= 1.05) & (abs(y) < 0.28) & (h >= 0.075) & (h < 0.235))
    if len(idx) < 3:
        return keep
    f = features(raw[idx])
    d = np.maximum(*(tree.query(f, distance_upper_bound=1.000001)[0] for tree in bank.trees))
    # At least one point disagrees with a bank by more than 60% of the
    # feature radius. Near-exact duplicates cannot support an edge.
    seeds = idx[d > 0.60]
    candidates = idx[d > 0.10]
    if len(candidates) < 3 or not len(seeds):
        return keep
    # On a large change retain the uncertain points without quadratic work.
    if len(seeds) > 128 or len(candidates) > 2048:
        keep[candidates] = True
        return keep
    pts = raw[candidates]
    for idx0 in seeds:
        delta = np.abs(pts - raw[idx0])
        near = (delta[:, 0] <= 0.010) & (np.einsum("ij,ij->i", delta, delta) <= 0.050**2)
        for flat_axis, span_axis in ((2, 1), (1, 2)):
            group = near & (delta[:, flat_axis] <= 0.006)
            if group.sum() < 3:
                continue
            v = pts[group, span_axis]
            if np.ptp(v) >= 0.030 and len(np.unique(np.rint(100 * v))) >= 3:
                keep[candidates[group]] = True
    return keep


def head_anchor(raw, h, near):
    return near & (h > 0.24) & (raw[:, 0] > 0.36) & (abs(raw[:, 1]) < 0.10)


ANCHOR_MIN45 = 120
MATCH_MIN45 = 0.80


def reference_stats(n, ratio):
    # Preserve both failures. Never decide a borderline match from a rounded log.
    failed = []
    if n < ANCHOR_MIN45:
        failed.append("POINT_COUNT")
    if ratio < MATCH_MIN45:
        failed.append("MATCH_RATIO")
    return dict(registered=not failed, anchor_n=int(n), anchor_match=float(ratio),
                anchor_matched=int(round(n * ratio)), anchor_failed45=failed,
                anchor_min45=ANCHOR_MIN45, match_min45=MATCH_MIN45)


def static_scan(raw, bank):
    """Pure CPU work. No detector masks, track, control or time history here."""
    x, y, z = raw.T
    h = fixed_height(raw)
    near, low = regions(raw, h)
    inner = (x > 0.1) & (x <= 0.359) & (abs(y) <= 0.189) & (h >= 0.075) & (h < 0.55)
    anchor = head_anchor(raw, h, near)
    m = np.zeros(len(x), bool)
    region = near | low
    nearby = raw[region]
    m[region] = bank.match(nearby)
    n = int(anchor.sum())
    ratio = float((m & anchor).sum()) / max(1, n)
    aligned = n >= ANCHOR_MIN45 and ratio >= MATCH_MIN45
    hot = np.zeros(len(x), bool)
    idx = region | inner
    # Reuse exactly the near/low subset. Inner points still get checked
    # against the density caps but must not contribute to the counts.
    density = getattr(bank, "excessive_nearby", None)
    excessive = density(nearby) if density is not None else bank.excessive(raw)
    hot[idx] = np.isin(keys(raw[idx]), excessive)
    # Bounding box strictly contains the three shipped AS2 base_link primitives.
    # Use the URDF SDF, not the broad-phase box, for the actual decision.
    zone = (x >= -0.11) & (x <= 0.34) & (abs(y) <= 0.12) & (abs(z) <= 0.16)
    body = np.zeros_like(m)
    if zone.any():
        body[zone] = fixed(raw[zone]) <= 0
    edges = object_edges(raw, h, bank)
    return h, near, low, inner, m, n, ratio, aligned, hot, idx, body, edges


def before_motion(raw, dt, end, seg, bank, fixed_support, series=None, prepared=None, joint_mask=None):
    h, near, low, inner, m, n, ratio, aligned, hot, idx, body, edges = (
        prepared if prepared is not None else static_scan(raw, bank)
    )
    reference = reference_stats(n, ratio)
    review = getattr(bank, "head_check63", None)
    if review is not None and reference["anchor_failed45"] == ["MATCH_RATIO"]:
        aligned = review(raw, head_anchor(raw, h, near), m, reference)
    body = body.copy()
    limb = moving_parts(raw, dt, end, series) if series is not None else np.zeros_like(m)
    if joint_mask is not None:
        limb = joint_mask.copy()
    rgb = overlap(raw, seg, idx | body | limb)
    body &= ~rgb
    limb &= ~rgb & ~body
    # In particular, neither all samples inside a box nor all dense voxels are "self".
    eligible = aligned & ~hot & ~rgb & ~body & ~limb & ~edges
    allowed = eligible & (h >= 0.075)
    head = allowed & near & m
    # Repetition alone cannot invalidate a pointwise position + ray match
    # to BOTH empty scans in the existing high head region. Never learn
    # anything from a live scene, and leave edge, mask and low checks intact.
    repeated_head = aligned & head_anchor(raw, h, near) & m & hot & ~rgb & ~body & ~limb & ~edges
    head |= repeated_head
    extra = allowed & inner & ~head
    extra[extra] = fixed_support.match(raw[extra])
    own = body | limb | head | extra
    # A weak low reflection still needs positive ground evidence after deskew.
    # Low raw samples may cross the positive threshold only after terrain alignment.
    # Mark them as hints only. Preserve them through deskew, require floor support below.
    low_hint = eligible & (low | (near & (h < 0.075))) & m & ~own
    return (
        own,
        low_hint,
        rgb,
        dict(
            **reference,
            urdf=int(body.sum()),
            leg=int(limb.sum()),
            head=int(head.sum()),
            repeated_head28=int(repeated_head.sum()),
            inner=int(extra.sum()),
            protected_rgb=int(rgb.sum()),
            over_density=int(hot.sum()),
            protected_edges=int(edges.sum()),
        ),
    )


def bins(i, j, mask):
    return np.bincount(i[mask] * N + j[mask], minlength=N * N).reshape(N, N).astype("f")


def separate(i, j, xyz, positive, negative, rgb):
    """No support sharing across signs. A repeat of one return is not three measurements."""
    if (positive & negative).any():
        raise ValueError("AMBIGUOUS_SIGN")
    pos = occupancy(bins(i, j, positive)) | (bins(i, j, positive & rgb) > 0)
    k = np.flatnonzero(negative)
    if len(k):
        # Distinct 1 cm locations, per scan. No accumulation of a singleton over time.
        k = k[np.unique(np.rint(xyz[k] * 100).astype(np.int32), axis=0, return_index=True)[1]]
    hits = bins(i, j, negative) > 0
    support = box(bins(i, j, k))
    confirmed = hits & (support >= 3)
    sparse = hits & ~confirmed
    return pos, confirmed, sparse


def rim_points(raw, env, src, h, k, i, j, ground, support_count, pos, neg, protected, bank, support, diag):
    """Only the *visible* edge of the chassis blind area. Never clear a cell by its address.
    k consists of positive, registered, dual-bank hints after density and RGB vetoes.
    The missing row behind the front lip is unknown, not free. Look outwards for
    two continuous, measured ground strips, then insist on repeatable raw samples.
    """
    if not len(k) or round(diag["anchor_match"],4) < 0.98 or not diag["registered"]:
        return np.empty(0, dtype=int)
    a, b = i[k], j[k]
    h0 = fixed_height(raw[src[k]])
    edge = (a == MID + round(0.36 / CELL)) & (abs(b - MID) <= 2)
    edge &= (env[k, 0] > 0.36) & (raw[src[k], 0] > 0.36) & (raw[src[k], 0] <= 0.39)
    edge &= (support_count == 4) & (h0 >= 0.055) & (h0 < 0.075) & (h[k] <= 0.090) & (h[k] - h0 <= 0.015)
    # The two strips must stay observed over the current row and next two rows.
    # Ground either under the return or flanking it on both sides is required.
    strip = ground[a[:, None], b[:, None] + [-1, 0, 1]].copy()
    for offset in (1, 2):
        strip &= ground[a[:, None] + offset, b[:, None] + [-1, 0, 1]]
    edge &= strip.sum(axis=1) >= 2
    candidates = k[edge]
    if not len(candidates):
        return candidates
    pts = raw[src[candidates]]
    # A third of the usual feature radius bounds absolute displacement by
    # 6 mm and ray deviation by ~0.5 degree, independently in both banks.
    feat = features(pts)
    tight = np.maximum(*(t.query(feat, distance_upper_bound=0.334)[0] for t in bank.trees)) <= 1 / 3
    candidates = candidates[tight & support.match(pts)]
    if not len(candidates):
        return candidates
    # Re-evaluate after the standard low-filter. Never reduce support for a
    # different elevated, protected or negative return in the same neighbourhood.
    conflict = pos | neg | protected
    conflict[candidates] = False
    nearby = box(bins(i, j, conflict))
    return candidates[nearby[i[candidates], j[candidates]] == 0]


def process(
    raw,
    dt,
    seg,
    line,
    row,
    anchor,
    bank,
    support,
    limit,
    series=None,
    evidence=False,
    audit18=False,
    prepared=None,
    joint_mask=None,
    collect32=False,
    rays=None,
    positive_min=POSITIVE_MIN,
):
    if (
        dt is None
        or raw.shape != (len(dt), 3)
        or not len(dt)
        or not np.isfinite(dt).all()
        or dt.min() < -0.25
        or dt.max() > 1e-5
    ):
        raise ValueError("INVALID_TIMING")
    if not 0.05 <= limit <= 0.100001:
        raise ValueError("INVALID_RELIEF")
    good = np.isfinite(raw[:,0]) & np.isfinite(raw[:,1]) & np.isfinite(raw[:,2])
    if not good.all():
        raw, dt = raw[good], dt[good]
        prepared = None
    if len(raw) < 80:
        raise ValueError("EMPTY_SCAN")
    own, hint, rgb, diag = before_motion(
        raw, dt, row["t"], seg, bank, support, series, prepared, joint_mask
    )
    ids = np.flatnonzero(~own)
    if not len(ids):
        raise ValueError("EMPTY_ENVIRONMENT")
    # This is the ONLY motion compensation call. No self points can reach this line.
    measured = raw[ids]
    if rays is None:
        corr, _, angle = deskew(measured, dt[ids], line, row["t"])
    else:
        corr, _, angle = deskew(measured, dt[ids], line, row["t"], rays=rays)
    valid = finite_local(corr) & finite_local(measured)
    env = corr[valid]
    src = ids[valid]
    fit = floor_plane(*env.T)
    if fit is None:
        raise ValueError("NO_DYNAMIC_FLOOR")
    plane, num = fit
    expected = anchor[1][:2] + slope(angle) - slope(anchor[0])
    diff = float(np.linalg.norm(plane[:2] - expected))
    if (
        not np.isfinite(plane).all()
        or not np.isfinite(diff)
        or diff > 0.052
        or abs(plane[2] - anchor[1][2]) > 0.09
        or num < 60
    ):
        raise ValueError("PLANE_IMU_DISAGREE")
    x, y, z = env.T
    h = z - (plane[0] * x + plane[1] * y + plane[2])
    protected = rgb[src] | overlap(env, seg, h >= 0.075)
    patch = relief(x, y, h, plane, seg, limit) & ~protected & (h >= -0.09)
    h[patch] = 0.0
    # Exclude the modeled chassis only. Swept clearance is not a self-return.
    # Joint filtering runs before deskew and Strict32 handles body-region BULK.
    core = (abs(x) <= 0.36) & (abs(y) <= 0.189)
    inner = (abs(raw[src, 0]) <= 0.36) & (abs(raw[src, 1]) <= 0.189)
    visible = ~(inner & core) | protected
    floor = (abs(h) <= 0.05) & ~core
    ground = counts(x[floor], y[floor]) > 0
    i, j = indices(x, y)
    ordinary, rgb_only = positive_candidates(h, visible, protected, positive_min)
    pos = ordinary | rgb_only
    diag["height36"] = dict(
        positive_min_m=positive_min,
        excluded_points=int(
            np.count_nonzero(visible & ~protected & (h >= RGB_BRAKE_MIN) & (h < positive_min))
        ),
        rgb_diagnostic_only=int(rgb_only.sum()),
    )
    neg = (h < -0.09) & visible
    k = np.flatnonzero(
        pos & hint[src] & ~protected & (h <= 0.27) & (x > 0.14) & (x < 1.2) & (abs(y) < 0.27)
    )
    a, b = i[k], j[k]
    surrounded = (ground[a - 1, b] & ground[a + 1, b]) | (ground[a, b - 1] & ground[a, b + 1])
    weak = fixed_height(raw[src[k]]) < 0.075
    support_count = box(ground)[a, b]
    support_ok = (support_count >= 5) & (ground[a, b] | surrounded)
    low = k[support_ok & (~weak | (h[k] <= 0.145))]
    diag["low_crossing_removed"] = int(np.count_nonzero(weak & support_ok & (h[k] <= 0.145)))
    pos[low] = False
    rim = rim_points(
        raw, env, src, h, k, i, j, ground, support_count, pos, neg, protected, bank, support, diag
    )
    if len(rim) and audit18:
        before = occupancy(bins(i, j, pos)) | (bins(i, j, pos & protected) > 0)
    pos[rim] = False
    if collect32:
        # Use all local post-deskew candidates before thresholding or binning.
        # Flags, dense tiles and RGB protection cannot write to the primary grid.
        # Vertical structure cues for place matching only. Never added to occupancy.
        landmark=visible & ~protected & (x>.45) & (h>=.20)
        low47=landmark & (h<.45)
        high47=landmark & (h>=.45)
        lower=bins(i,j,low47)>0
        upper=bins(i,j,high47)>0
        diag["_place47"]=np.argwhere(lower & (box(upper.astype(np.uint8))>0))-MID
        use32 = (pos & ordinary) | neg
        if rays is not None:
            rays.update(origin=rays["origin"][valid][use32], source=src[use32],
                        protected=protected[use32])
        diag["_points32"] = np.column_stack(
            (np.rint(1000 * env[use32]), np.rint(1000 * h[use32]), np.where(pos[use32], 1, -1))
        ).astype(np.int32)
    up, down, sparse = separate(i, j, env, pos, neg, protected)
    diag["rim_removed"] = int(len(rim))
    if audit18:
        if audit18 == "rgb":
            use = (pos & up[i, j]) | (neg & down[i, j])
            diag["_rgb18"] = np.column_stack((env[use], h[use], i[use] - MID, j[use] - MID, neg[use]))
        # Recover the pre-rim occupancy by adding this delta.
        lost = (before & ~(up | down)) if len(rim) else np.zeros_like(up)
        diag["rim_delta"] = (np.argwhere(lost) - MID).tolist()
        mask = (pos | neg) & (abs(x) <= 1.04) & (abs(y) <= 0.33)
        keep = np.flatnonzero(mask)
        take = np.r_[rim, keep]  # Decide on the complete ROI. Only the logger may sample.
        diag["near18_total"] = len(rim) + len(keep)
        diag["near18_truncated"] = bool(len(take) < diag["near18_total"])
        selected = src[take]
        flags = (
            pos[take].astype(int)
            + 2 * neg[take]
            + 4 * protected[take]
            + 8 * hint[selected]
            + 16 * up[i[take], j[take]]
            + 32 * down[i[take], j[take]]
            + 64 * ~(pos[take] | neg[take])
        )
        diag["near18"] = (
            np.column_stack(
                (
                    np.rint(raw[selected] * 1000),
                    np.rint(env[take] * 1000),
                    np.rint(fixed_height(raw[selected]) * 1000),
                    np.rint(h[take] * 1000),
                    i[take] - MID,
                    j[take] - MID,
                    flags,
                )
            )
            .astype(np.int64)
            .tolist()
        )
    if evidence:
        # Keep original coordinates and source offsets for the next near-field audit.
        use = (pos | neg) & (abs(x) <= 1.2) & (abs(y) <= 0.65)
        selected = src[use]
        flags = (
            pos[use].astype(int)
            + 2 * neg[use]
            + 4 * protected[use]
            + 8 * inner[use]
            + 16 * up[i[use], j[use]]
            + 32 * down[i[use], j[use]]
        )
        diag["_points"] = np.column_stack(
            (
                np.rint(raw[selected] * 1000),
                np.rint(env[use] * 1000),
                np.rint(h[use] * 1000),
                np.rint(dt[selected] * 10000),
                i[use] - MID,
                j[use] - MID,
                flags,
            )
        ).astype(np.int16)
    diag.update(
        raw=len(raw),
        pre_removed=int(own.sum()),
        deskewed=len(ids),
        low=len(low),
        plane=plane.tolist(),
        imu_error=round(diff, 5),
        relief=int(patch.sum()),
        negative_samples=int(neg.sum()),
        crossed_unmatched=int((inner & ~core & pos).sum()),
        blind_core=int(((h >= 0.075) & ~visible).sum()),
    )
    return ground, up | down, down, sparse, diag, raw[own, :2]


def review(p, ground, g, registered, support):
    """Paired grid audit only. R6.14 contains no complete raw scans or synchronized masks.
    Preserve cells with unknown provenance and outside the complete 3x3 neighbourhood.
    """
    p = p.astype(np.int32)
    x, y, z, xx, yy, h, u, v, b, dt, gap, ring, amp = p.T
    if (abs(u) > MID).any() or (abs(v) > MID).any():
        raise ValueError("GRID_INDEX")
    i, j = u + MID, v + MID
    rgb, neg, retained = (b & 8) > 0, (b & 4) > 0, (b & 2) > 0
    old_removed = retained & ((b & 48) > 0) & ~neg & ~rgb
    pos = (retained | rgb) & ~old_removed & ~neg
    old_near = (pos | neg) & g[i, j] & OLD_CIRCLE[i, j]
    raw = p[:, :3] / 1000.0
    inner = (x <= 359) & (x >= 101) & (abs(y) <= 189)
    crossed = pos & inner & ((xx >= 361) | (abs(yy) >= 191))
    extra = registered & crossed & ~rgb & (h >= 75) & (fixed_height(raw) >= 0.075)
    extra[extra] = support.match(raw[extra])
    remove = extra | (((b & 192) > 0) & pos & ~rgb)
    stay = pos & ~remove
    up, down, sparse = separate(i, j, p[:, 3:6] / 1000.0, stay, neg, rgb)
    affected = box(bins(i, j, old_removed | remove | neg)) > 0
    update = AUDIT & affected & (bins(i, j, pos | neg) > 0)
    grid = g.copy()
    grid[update] &= (up | down)[update]
    alone = int(old_near.sum()) == 1 and int((old_near & neg).sum()) == 1
    diag = dict(
        registered=bool(registered),
        old_single=alone,
        old_single_still_drop=bool(alone and (down[i, j] & old_near).any()),
        negative_samples=int(neg.sum()),
        extra=int(remove.sum()),
        crossed=int(crossed.sum()),
        changed=int((grid != g).sum()),
        unknown_old=int((g & OLD_CIRCLE & (bins(i, j, pos | neg) == 0)).sum()),
    )
    return ground, grid, down & grid, sparse & AUDIT, diag, raw[old_removed | remove, :2]
