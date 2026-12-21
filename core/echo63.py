"""Fixed, bounded near-echo subtraction for this AS2. Never train on a running scene.

The operator-confirmed empty scenes are quantised in body x/y and height above
the local floor. Only the narrow supported cells are eligible. Reference counts
include points inside the old body rectangle, as these anchor the scan signature.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

STEP = 0.05
SHAPE = (22, 16, 11)
COUNT = int(np.prod(SHAPE))
NAMES = ("front", "left", "low")
MIN_MATCH = np.array([1.0, 0.72, 0.65, 0.58])
DIGEST = "9f46bbcd656abf5cb89c4370104e1eca531b463621320e1a6c384c302725ea4c"


def load(name, digest):
    data = Path(__file__).with_name(name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("AS2 回波参考文件校验失败")
    info = json.loads(data)
    ref = np.zeros(SHAPE, np.int32)
    for x, y, h, n in info["bins"]:
        ref[x, y + 4, h] = n
    return ref, np.asarray(info["floor"])


REF, PLANE = load("echo_reference.json", DIGEST)
REF_B, PLANE_B = load(
    "echo_reference_b.json", "c1523d3377b461ba648f3eedf2058852a87c75e6c0c50bf0548008f2b7b0d23c"
)
I, J, K = np.indices(SHAPE)
J -= 4
ZONE = np.zeros(SHAPE, np.int8)
ZONE[(I >= 7) & (I <= 12) & (np.abs(J) <= 3) & (K >= 2)] = 1
ZONE[(I >= 4) & (I <= 9) & (J >= 4) & (K >= 2) & (K <= 4)] = 2
ZONE[(I >= 13) & (np.abs(J) <= 4) & (K >= 2) & (K <= 4)] = 3
if np.any(((REF > 0) | (REF_B > 0)) & (ZONE == 0)):
    raise ValueError("Echo reference outside allowed support")
Z = ZONE.ravel()


def totals(data):
    return np.bincount(Z, weights=data.ravel(), minlength=4)


def limits(REF):
    BASE = totals(REF)
    COL = REF.sum(axis=2)
    # Local count envelopes. Preserve a whole column if its mass increases substantially.
    COLUMN_CAP = COL + np.ceil(3.25 * np.sqrt(COL))
    CAP = np.where(REF > 0, REF + np.ceil(3.25 * np.sqrt(REF)), 0)
    vertical = np.zeros_like(REF)
    vertical[:, :, 1:] = REF[:, :, :-1]
    vertical[:, :, :-1] = np.maximum(vertical[:, :, :-1], REF[:, :, 1:])
    # Height quantisation near a 5 cm boundary can move a few echoes one bin up/down.
    CAP = np.where((REF == 0) & (vertical >= 3), np.minimum(3, np.ceil(np.sqrt(vertical))), CAP)
    CAP = np.where((ZONE == 3) & (vertical > 0) & (CAP == 0), 2, CAP)
    CAP = np.where(ZONE == 0, 0, CAP)

    return REF, BASE, COL, COLUMN_CAP, CAP


BANK = {"A": limits(REF), "B": limits(REF_B)}


def decide(now, ground, plane, *, only_a=False):
    """Classify a whole scan against each template. Never union the two masks."""
    stats = dict(
        mode="NOT_MATCHED",
        removed=0,
        applied=[],
        scores={},
        reference="NONE",
        left_profile="NONE",
        left_scores={},
        left_bins_total=int(totals(now)[2]),
    )
    reject = np.zeros(SHAPE, dtype=bool)
    obs = totals(now)
    matches = {}
    for key, (ref, base, *_) in BANK.items():
        if only_a and key != "A":
            continue
        p = PLANE if key == "A" else PLANE_B
        if abs(plane[2] - p[2]) > 0.048 or np.linalg.norm(plane[:2] - p[:2]) > 0.095:
            continue
        score = totals(np.minimum(ref, now)) / np.maximum(1, np.maximum(base, obs))
        matches[key] = score
        stats["left_scores"][key] = round(float(score[2]), 3)
    if not matches:
        stats["mode"] = "POSE_MISMATCH"
        return reject, stats
    anchored = [name for name, sc in matches.items() if sc[1] >= MIN_MATCH[1]]
    good = [name for name in anchored if matches[name][2] >= MIN_MATCH[2]]
    # Use B only if the operator-confirmed B shape matches. No new left match,
    # or conflicting matches, means no subtraction in the left-hand volume.
    pick = good[0] if len(good) == 1 else (anchored or list(matches))[0]
    overlap = matches[pick]
    stats["scores"] = {name: round(float(overlap[g]), 3) for g, name in enumerate(NAMES, 1)}
    if not anchored:
        return reject, stats
    stats["reference"] = pick
    matched = overlap >= MIN_MATCH
    matched[0] = False
    matched[2] = len(good) == 1
    if matched[2]:
        stats["left_profile"] = pick
    else:
        stats["left_profile"] = "UNMATCHED" if not good else "AMBIGUOUS"
    _, _, COL, COLUMN_CAP, CAP = BANK[pick]
    # Do not subtract one part from a column containing unexplained high returns.
    mass = (now * (ZONE > 0)).sum(axis=2)
    excess = (now - CAP).clip(min=0) * (ZONE > 0)
    keep_column = (mass > COLUMN_CAP) | (excess.sum(axis=2) >= 3)
    can = matched[ZONE] & (CAP > 0) & (now <= CAP) & ~keep_column[:, :, None]
    # The low tail is only a candidate when actual floor is visible in its vicinity.
    # This does not create ground points or fill gaps.
    if matched[3]:
        support = cv2.boxFilter(ground, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT) >= 12
        can &= (ZONE != 3) | support[:, :, None]
        # Two weak low returns may land together outside a reference cell.
        # Require a dense floor in the same bin and at most four unmodelled low
        # returns in the entire 15 cm neighbourhood. Retain any vertical cluster.
        residual = (now * ~can).sum(axis=2).astype(np.float32)
        small = cv2.boxFilter(residual, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) <= 4
        linked = cv2.dilate((COL > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        weak = linked & (ground >= 12) & (residual <= 2) & small & (now[:, :, 3:].sum(axis=2) == 0)
        can[:, :, 2] |= (ZONE[:, :, 2] == 3) & (COL == 0) & weak

    stats["applied"] = [name for g, name in enumerate(NAMES, 1) if matched[g]]
    return can, stats


def filter_points(x, y, h, positive, plane, audit=None):
    ix = np.flatnonzero((x >= 0.17) & (x <= 1.08) & (y >= -0.23) & (y <= 0.58) & (h >= 0.075) & (h < 0.525))
    i, j, k = (np.rint(t[ix] / STEP).astype(np.int32) for t in (x, y, h))
    j += 4
    use = (i >= 0) & (i < 22) & (j >= 0) & (j < 16) & (k >= 2) & (k < 11)
    ix = ix[use]
    ids = (i[use] * 16 + j[use]) * 11 + k[use]
    now = np.bincount(ids, minlength=COUNT).reshape(SHAPE)
    fg = (x >= 0.55) & (x <= 1.10) & (np.abs(y) <= 0.3) & (np.abs(h) <= 0.05)
    fx = np.rint(x[fg] / STEP).astype(np.int32)
    fy = np.rint(y[fg] / STEP).astype(np.int32) + 4
    ok = (fx >= 0) & (fx < 22) & (fy >= 0) & (fy < 16)
    ground = np.bincount(fx[ok] * 16 + fy[ok], minlength=22 * 16).reshape(22, 16).astype(np.float32)
    can, stats = decide(now, ground, plane)
    if audit is not None:
        audit.update(ix=ix, ids=ids, now=now, ground=ground)
    erase = can.ravel()[ids] & positive[ix]
    out = positive.copy()
    out[ix[erase]] = False
    stats["removed"] = int(erase.sum())
    if stats["reference"] != "NONE":
        stats["mode"] = "FILTERED" if stats["removed"] else "NO_SUBTRACTION"
    stats["by_zone"] = {name: int(n) for name, n in zip(NAMES, np.bincount(Z[ids[erase]], minlength=4)[1:])}
    return out, stats
