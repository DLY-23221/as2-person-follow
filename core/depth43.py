"""Read-only metric estimates. No inferred motion commands."""

import cv2
import numpy as np


# SDK AS2: engineering camera axes -> optical right, down, forward = [Y, X, -Z].
# R1: candidate centre-region pinhole fit only. No automatic calibration promotion.
def ortho(m):
    u, _, v = np.linalg.svd(np.array(m, dtype=float))
    r = u @ v
    if np.linalg.det(r) < 0.99999:
        raise ValueError("reflection")
    return r


CAD = ortho([[-0.104131, -0.009110, 0.994522], [-0.087156, 0.996195, 0], [-0.990737, -0.086678, -0.104528]])
AXIS = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
ROT = {"CAD": CAD, "CAD_Z90": CAD @ AXIS}
TL = np.array([0.276663160, 0, 0.078862547])
RC = ortho([[0, -0.104528, 0.994522], [-1, 0, 0], [0, -0.994522, -0.104528]])
TC = np.array([0.260949879, 0.058425665, 0.083565534])
K = np.array([[540.0, 0, 981.382], [0, 538.758, 555.539], [0, 0, 1.0]])
D = np.array([0.0741864, -0.0674602, 0.0, 0.0, 0.0])
R2MAX = float(max(np.roots([5 * D[1], 3 * D[0], 1.0])))


# Fixed from the three previous positions. The new LEFT sample does not change either coefficient.
X_SCALE = 1.072361505899675
X_BIAS = -14.828959530479947
MODELS = ("CAD_Z90", "X_TEST")


def parameters():
    return dict(
        size=[1920, 1080],
        model="OpenCV pinhole Brown, R1 centre estimate",
        K=K.tolist(),
        D=D.tolist(),
        radial_branch_r2_max=R2MAX,
        R_base_lidar={k: v.tolist() for k, v in ROT.items()},
        t_base_lidar_m=TL.tolist(),
        R_base_optical=RC.tolist(),
        t_base_optical_m=TC.tolist(),
        optical_from_CAD=["Y", "X", "-Z"],
        X_TEST=dict(
            parent="CAD_Z90",
            equation="round((u-960)*scale+960+bias)",
            scale=X_SCALE,
            bias=X_BIAS,
            old_positions=["CENTER_LARGE", "CENTER_SMALL", "RIGHT"],
            test_position="LEFT",
            applied_to_control=False,
        ),
        verified=False,
    )


def project_pair(raw):
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("expect Nx3")
    # Gate the physical volume, then the monotone central portion of the R1 pinhole model.
    ok = np.isfinite(raw).all(axis=1) & (np.abs(raw) < 10).all(axis=1)
    original = np.flatnonzero(ok)
    base = raw[ok] @ ROT["CAD_Z90"].T + TL
    cam = (base - TC) @ RC
    good = (
        (base[:, 0] > 0.54)
        & (cam[:, 2] > 0.18)
        & (np.square(base[:, :2]).sum(1) < 64)
        & (np.square(cam[:, :2]).sum(1) < R2MAX * cam[:, 2] ** 2)
    )
    c = cam[good]
    xy = c[:, :2] / c[:, 2, None]
    r2 = (xy * xy).sum(1)
    norm = xy * (1 + D[0] * r2 + D[1] * r2**2)[:, None]
    uv = np.rint(norm * K.diagonal()[:2] + K[:2, 2]).astype(np.int32)
    alt = uv.copy()
    alt[:, 0] = np.rint((uv[:, 0] - 960) * X_SCALE + 960.0 + X_BIAS).astype(np.int32)
    return original[good], base[good], uv, alt


def summarize(points):
    x, y = np.median(points[:, :2], axis=0)
    return dict(
        x_m=round(float(x), 4),
        y_m=round(float(y), 4),
        range_m=round(float(np.hypot(x, y)), 4),
        bearing_deg=round(float(np.degrees(np.arctan2(y, x))), 3),
        support=int(len(points)),
    )


def component(base, uv, m, box, *, review_background=False, exclusive39=None):
    x, y, w, h = box
    u, v = uv.T
    zone = (v >= y + 0.19 * h) & (v < y + 0.76 * h)
    inds = np.flatnonzero(zone & (u >= x + 0.12 * w) & (u < x + 0.88 * w))
    sel = inds[m[v[inds], u[inds]] > 0]
    if exclusive39 is not None:
        # Preserve the full projected scene for the two flank/wall checks.
        sel = sel[exclusive39[sel]]
    note = {"torso_points": len(sel)}

    def bad(why):
        return {**note, "status": why}, np.empty(0, dtype=int)

    if len(sel) < 12:
        return bad("SPARSE")
    # Diagnostic only, usable for a zero-translation recheck. Include the
    # closest layer even when another component has a larger population.
    note["front44"]=float(base[sel,0].min())
    ax,ay=np.median(base[sel,:2],axis=0)-TC[:2]
    note["azimuth44"]=float(np.degrees(np.arctan2(ay,ax)))
    r = np.linalg.norm(base[sel, :2], axis=1)
    order = np.argsort(r)
    sets = np.split(order, np.flatnonzero(np.diff(r[order]) > 0.19) + 1)
    sets.sort(key=len, reverse=True)
    g = sets[0]
    note["largest_fraction"] = round(len(g) / len(sel), 3)
    if len(g) < 12 or len(g) < 0.62 * len(sel):
        return bad("MIXED_DEPTH")
    if len(sets) > 1 and len(sets[1]) >= max(10, 0.30 * len(g)):
        # Only the secondary projection may retry. A distinct nearer layer
        # could be a person in front of the target, so never skip that layer.
        note["nearer37"] = any(len(q) >= 10 and r[q[0]] < r[g[0]] for q in sets[1:])
        note["runner37"] = {"count": len(sets[1]), "range_m": round(float(np.median(r[sets[1]])), 4)}
        note["main37_m"] = round(float(np.median(r[g])), 4)
        if not review_background or note["nearer37"]:
            return bad("TWO_LAYERS")
        note["background37"] = True
    s = r[g]
    p10, p90 = np.quantile(s, [0.10, 0.90])
    note["depth_span_m"] = round(float(p90 - p10), 4)
    if p90 - p10 > 0.50:
        return bad("WIDE_DEPTH")
    median = float(np.median(s))
    kept = sel[g[np.abs(s - median) < 0.29]]
    if len(kept) < 12 or np.ptp(v[kept]) < 0.14 * h:
        return bad("LOW_COVERAGE")
    # A wall continuing immediately outside the box is evidence against a person return.
    # On each side compare forward depth rather than radial range.
    flanks = []
    for left, right in ((x - 0.60 * w, x - 0.05 * w), (x + 1.05 * w, x + 1.60 * w)):
        flank = np.flatnonzero(zone & (u >= left) & (u < right) & (u >= 0) & (u < 1920))
        if len(flank) < 10:
            continue
        fx = base[flank, 0]
        closer = np.mean(np.abs(fx - np.median(base[kept, 0])) < 0.16)
        flanks.append(float(closer))
    note["flank_same_depth"] = [round(f, 3) for f in flanks]
    if len(flanks) == 2 and min(flanks) > 0.62:
        return bad("POSSIBLE_WALL")
    return {**note, "status": "OK", **summarize(base[kept])}, kept


def estimate(raw, mask, *, prior37=None, projected39=None, exclusive39=None, review_wide=False):
    if mask is None or mask.shape != (1080, 1920):
        raise ValueError("mask must be 1920x1080")
    m = mask.astype(np.uint8, copy=False)
    box = cv2.boundingRect(m)
    x, y, w, h = box
    result = {"status": "NO_SUPPORT"}
    none = np.empty(0, dtype=int)

    def bad(why):
        return {**result, "status": why}, none, None

    if w < 20 or h < 90:
        return bad("SMALL")
    if x < 3 or x + w >= 1918:
        return bad("EDGE_CROP")
    if y < 3 and y + h >= 1078:
        return bad("BODY_CROP")
    core = cv2.erode(m, np.ones((5, 5), np.uint8))
    orig, base, uv, alt = project_pair(raw) if projected39 is None else projected39
    first, i = component(base, uv, core, box, exclusive39=exclusive39)
    second, j = component(base, alt, core, box, exclusive39=exclusive39)
    result.update(CAD_Z90=first, X_TEST=second)
    # Either projection can include a background tail. Keep the original
    # primary/secondary ordering for all later cross-projection checks.
    if review_wide and {first["status"], second["status"]} == {"WIDE_DEPTH", "OK"}:
        primary = first["status"] == "WIDE_DEPTH"
        wide, narrow, pixels, trusted = (first, second, uv, j) if primary else (second, first, alt, i)
        if (min(wide["largest_fraction"], narrow["largest_fraction"]) >= .90
                and len(trusted) >= 100 and narrow["depth_span_m"] <= .25
                and min(wide["front44"], narrow["front44"]) >= 1.5
                and abs(wide["front44"] - narrow["front44"]) <= .12
                and abs(wide["front44"] - narrow["x_m"]) <= .25):
            foreground = np.zeros(len(base), dtype=bool)
            foreground[trusted] = True
            retry, shared = component(base, pixels, core, box, exclusive39=foreground)
            if (retry["status"] == "OK" and len(shared) >= max(100, .50 * wide["torso_points"],
                                                               .60 * len(trusted))
                    and retry["depth_span_m"] <= .25
                    and np.hypot(narrow["x_m"] - retry["x_m"], narrow["y_m"] - retry["y_m"]) <= .10):
                result.update(review63="SEED_ONLY", primary63=retry if primary else first,
                              wide_projection64="CAD_Z90" if primary else "X_TEST")
                if not primary:
                    result["secondary63"] = retry
                if (prior37 is not None and 0 < prior37[2] <= .24
                        and np.hypot(retry["x_m"] - prior37[0], retry["y_m"] - prior37[1])
                            <= .22 + 2.3 * prior37[2]):
                    result["review63"] = "SHARED_TORSO"
                    if primary:
                        first, i = retry, shared
                    else:
                        second, j = retry, shared
    if len(i) and second["status"] == "TWO_LAYERS":
        result["review37"] = "NEARER_LAYER" if second["nearer37"] else "UNRESOLVED"
        if (not second["nearer37"] and prior37 is not None and first["largest_fraction"] >= 0.90 and len(i) >= 25
                and np.hypot(first["x_m"] - prior37[0], first["y_m"] - prior37[1]) <= 0.22 + 2.3 * prior37[2]):
            retry, shared = component(base, alt, core, box, review_background=True, exclusive39=exclusive39)
            if retry["status"] == "OK" and retry.get("background37"):
                ids = np.intersect1d(i, shared, assume_unique=True)
                if (len(ids) >= max(25, 0.5 * len(i))
                        and np.hypot(first["x_m"] - retry["x_m"], first["y_m"] - retry["y_m"]) <= 0.15):
                    result.update(review37="SHARED_BACKGROUND", secondary37=retry)
                    second, j = retry, shared
    if not len(i) or not len(j):
        return bad(first["status"] if not len(i) else second["status"])
    diff = float(np.hypot(first["x_m"] - second["x_m"], first["y_m"] - second["y_m"]))
    result["xy_disagreement_m"] = round(diff, 4)
    if diff > 0.20:
        return bad("PROJECTION_DISAGREEMENT")
    common = np.intersect1d(i, j, assume_unique=True)
    result["common_fraction"] = round(len(common) / min(len(i), len(j)), 3)
    if len(common) < 10 or result["common_fraction"] < 0.26 or np.ptp(uv[common, 1]) < 0.10 * h:
        return bad("LOW_SHARED_SUPPORT")
    result.update(status="OK", **summarize(base[common]))
    return result, orig[common], alt[common]


class Continuity:
    """Reject isolated jumps. Do not propagate old range when a measurement is missing."""

    def __init__(self):
        self.last = None

    def update(self, row, t):
        if row["status"] != "OK":
            return row
        if self.last:
            dt = t - self.last[0]
            jump = np.hypot(row["x_m"] - self.last[1], row["y_m"] - self.last[2])
            if dt <= 0 or (dt < 0.65 and jump > 0.22 + 2.3 * dt):
                return without_distance(row, "RANGE_JUMP")
        self.last = (t, row["x_m"], row["y_m"])
        return row


def without_distance(row, why):
    return {
        **{k: v for k, v in row.items() if k not in ("x_m", "y_m", "range_m", "bearing_deg", "support")},
        "status": why,
    }
