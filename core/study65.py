"""Read-only AS2 hypothesis test. Fixed reference, no online training or motion I/O."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from echo63 import SHAPE, I, J, K

NOSE = (I >= 7) & (I <= 12) & (abs(J) <= 3) & (K >= 2)
SIDE = (I >= 5) & (I <= 7) & (J >= 4) & (J <= 5) & (K >= 9)
TAIL = (I >= 13) & (I <= 21) & (abs(J) <= 4) & (K >= 2) & (K <= 4)
AREA = NOSE | SIDE | TAIL
ANCHOR = (I >= 7) & (I <= 8) & (abs(J) <= 2) & (K >= 5)


def load_reference():
    raw = Path(__file__).with_name("ref65.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "91ee5f620987e17f2d5d5066d55544ed3613231eb1b18756681ef9cd49510637":
        raise ValueError("R6.5 参考文件校验失败")
    ref = json.loads(raw)
    mean = np.zeros(SHAPE)
    freq = np.zeros(SHAPE, int)
    peak = np.zeros(SHAPE, int)
    for i, j, k, total, count, maximum in ref["data"]:
        if not AREA[i, j + 4, k]:
            raise ValueError("R6.5 回波参考超界")
        mean[i, j + 4, k] = total / ref["n"]
        freq[i, j + 4, k] = count
        peak[i, j + 4, k] = maximum
    # Heuristic count envelopes, not statistical confidence intervals.
    cap = np.where(freq >= 2, np.ceil(mean + 4 * np.sqrt(mean)), 0)
    # Dense returns at the top of the bracket move between height bins.
    # Allow bounded variation only where the reference already has support.
    top = (cap > 0) & (K >= 7) & ANCHOR
    cap = np.where(
        top,
        np.maximum(
            np.maximum(cap, np.minimum(8, peak + 3)),
            np.ceil(mean + 4 * np.sqrt(mean) + np.minimum(15, mean * 0.2)),
        ),
        cap,
    )
    cap = np.where((cap > 0) & (mean < 1), np.maximum(cap, np.minimum(2, peak)), cap)
    col = mean.sum(2)
    limit = np.ceil(col + 4 * np.sqrt(col) + np.where(col > 200, 0.04 * col, 0))
    return mean, cap, limit, np.asarray(ref["plane"])


MEAN, CAP, LIMIT, PLANE65 = load_reference()


def box(a):
    return cv2.boxFilter(a.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)


def decide65(now, support, plane):
    def score(mask):
        return float(np.minimum(MEAN, now)[mask].sum() / max(1, MEAN[mask].sum(), now[mask].sum()))

    core, front, low = map(score, (ANCHOR, NOSE, TAIL))
    stats = {
        "reference": "NONE",
        "scores": {"anchor": round(core, 4), "front": round(front, 4), "low": round(low, 4)},
        "left_profile": "NO_LOW_RETURNS" if not now[5:8, 8:10, 2:5].any() else "LOW_RETURNS_PRESENT",
        "left_scores": {},
        "applied": [],
        "mode": "UNMATCHED",
        "edge_enabled": False,
    }
    reject = np.zeros(SHAPE, bool)
    if abs(plane[2] - PLANE65[2]) > 0.025 or np.linalg.norm(plane[:2] - PLANE65[:2]) > 0.04:
        stats["mode"] = "POSE_MISMATCH"
        return reject, stats
    if core < 0.92 or front < 0.86:
        return reject, stats
    # Only small, recurring volumes in the upper side area are modelled.
    # New vertical or lateral structure in a column must still be represented.
    obs = now * AREA
    nearby = box(support)[:, :, None]
    valid = (CAP > 0) & (now <= CAP)
    valid &= (NOSE & ((I <= 10) | (nearby >= 18))) | SIDE | (TAIL & (low >= 0.70) & (nearby >= 40))
    # A failed individual bin remains occupied. A large anomaly vetoes the
    # column as well. No unsupported bin is eligible for subtraction.
    veto = ((obs - CAP).clip(min=0).sum(2) >= 10) | (obs.sum(2) > LIMIT)
    valid &= ~veto[:, :, None]
    stats.update(
        reference="C",
        mode="MATCHED_C",
        edge_enabled=bool(low >= 0.70),
        applied=["nose", "upper_side"] + (["floor_tail"] if low >= 0.70 else []),
        veto_columns=int(veto.sum()),
    )
    return valid, stats


def fringe_points(x, y, h, src, hit):
    """Only normally projected low points just beyond the old 3-D table.
    Coordinates must be the original per-point coordinates, never inferred from XYZ cell centres.
    """
    from path6 import MID, indices

    ii, jj = indices(x[src], y[src])
    i, j = ii - MID, jj - MID
    border = ((i >= 13) & (i <= 21) & (j == -5)) | ((i == 22) & (np.abs(j) <= 4))
    return src[border & ~hit & (h[src] >= 0.075) & (h[src] <= 0.11)]


def edge_columns(potential, before, floor, enabled):
    """Sparse 7.5–11 cm returns with actual floor in all nine cells.
    Refuse to remove any column with an additional obstacle, drop, or RGB hit.
    """
    from path6 import MID

    if not enabled:
        return np.zeros_like(floor, dtype=bool)
    i, j = np.indices(floor.shape) - MID
    border = ((i >= 13) & (i <= 21) & (j == -5)) | ((i == 22) & (np.abs(j) <= 4))
    return (
        border
        & (potential > 0)
        & (potential <= 2)
        & (before == potential)
        & (box(floor) == 9)
        & (box(before) <= 4)
    )


def proposal(x, y, h, positive, plane, inputs, pre_counts, floor, data, paired):
    from audit63 import sparse
    from path6 import counts, indices

    can, stats = decide65(inputs["now"], inputs["ground"], plane)
    region = np.flatnonzero(positive & (x > 0.19) & (x < 1.14) & (np.abs(y) <= 0.31))
    a, b, c = plane
    z = a * x[region] + b * y[region] + c + h[region]
    strict = np.zeros(SHAPE[:2], bool)
    peak = np.zeros(SHAPE[:2], np.int32)
    inputs["locations610"] = []
    veto = density_veto(np.column_stack((x[region], y[region], z)), strict, peak, inputs["locations610"])
    inputs["peak69"] = sparse(peak)
    inputs["strict68"] = sparse(strict)
    can[veto] = False
    stats["density_veto_columns"] = int(veto.sum())
    src, _, hit = data
    ids = fringe_points(x, y, h, src, hit) if paired else np.array([], dtype=int)
    potential = counts(x[ids], y[ids])
    allowed = edge_columns(potential, pre_counts, floor, stats["edge_enabled"])
    remove = np.zeros(len(x), bool)
    ix = inputs["ix"]
    remove[ix] = can.ravel()[inputs["ids"]]
    remove[ids] = allowed[indices(x[ids], y[ids])]
    remove &= positive
    stats["removed"] = int(remove.sum())
    stats["edge_removed"] = int(potential[allowed].sum())
    stats["by_zone"] = {
        name: int((remove[ix] & mask.ravel()[inputs["ids"]]).sum())
        for name, mask in (("nose", NOSE), ("upper_side", SIDE), ("floor_tail", TAIL))
    }
    stats["by_zone"]["edge"] = stats["edge_removed"]
    return positive & ~remove, stats, sparse(potential), sparse(veto)


def _keys(pts):
    x, y, z = np.rint(pts / 0.005).astype(np.int64).T
    return ((x * 256) + (y + 128)) * 1024 + (z + 512)


def _load_peaks():
    raw = Path(__file__).with_name("density65.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "af80f206f232b882deebd20a9cee895c2d9e06d556ca7907c82b4d44e5dffe5b":
        raise ValueError("R6.5 局部点数参考校验失败")
    peaks = np.array(json.loads(raw)["peaks"])
    return dict(zip(_keys(peaks[:, :3] * 0.005), peaks[:, 3]))


PEAKS = _load_peaks()


def density_veto(xyz, strict=None, peak=None, locations=None):
    """A new tight cluster can only veto deletion. All coordinates in body axes.
    The 5 mm bins are counting bins, not a claim of sensor accuracy."""
    x, y, z = xyz.T
    use = (x > 0.19) & (x < 1.14) & (np.abs(y) <= 0.31) & (np.abs(z) < 1.6)
    xyz = xyz[use]
    veto = np.zeros(SHAPE[:2], bool)
    if len(xyz) < 4:
        return veto
    key, first, num = np.unique(_keys(xyz), return_index=True, return_counts=True)
    many = num >= 4
    if not many.any():
        return veto
    key, first, num = key[many], first[many], num[many]
    x, y, z = xyz[first].T
    outside = (z < -0.05) | (x > 0.46) | (np.abs(y) > 0.10)
    ceiling = np.array([max(10, 2 * PEAKS.get(k, 0) + 5) for k in key])
    spike = outside | (num >= ceiling)
    i = np.rint(x[spike] / 0.05).astype(int)
    j = np.rint(y[spike] / 0.05).astype(int) + 4
    ok = (i >= 0) & (i < SHAPE[0]) & (j >= 0) & (j < SHAPE[1])
    veto[i[ok], j[ok]] = True
    if locations is not None:
        ix = np.flatnonzero(spike & (num > 16))
        for t in ix[np.argsort(-num[ix])[:16]]:
            locations.append([int(round(q / 0.005)) for q in (x[t], y[t], z[t])] + [int(num[t])])
    if peak is not None:
        np.maximum.at(peak, (i[ok], j[ok]), num[spike][ok])
    if strict is not None:
        # Keep the baseline veto intact. Only two previously observed 5 mm
        # head peaks may be reviewed. A different peak in the same column wins.
        known = np.isin(key[spike], HEAD_KEYS) & (num[spike] <= 16)
        # A single four-count low peak may be reviewed only with the independent
        # template, floor, duration and RGB tests in stability68.
        low = (i >= 13) & (i <= 21) & (j <= 8) & (num[spike] == 4)
        hard = ok & ~(known | low)
        strict[i[hard], j[hard]] = True
    return veto


HEAD_KEYS = _keys(np.array([[0.380, 0.035, 0.075], [0.390, 0.0, 0.060]]))
