"""ReID evidence and selection metadata."""

from __future__ import annotations


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return float(w * h / max(union, 1))


def measures(lock, p):
    h = int(p.box[3] - p.box[1])
    reason = "ELIGIBLE"
    if p.confidence < lock.detect["eligible_conf"]:
        reason = "LOW_CONF"
    elif h < lock.detect["min_height_px"]:
        reason = "SHORT_BOX"
    elif p.mask is None:
        reason = "NO_MASK"
    row = dict(
        id=int(p.tid),
        confidence=round(float(p.confidence), 5),
        height_px=h,
        box=[int(x) for x in p.box],
        gate=reason,
    )
    if lock.anchor is not None:
        a = float(p.feat @ lock.anchor)
        b = float(p.feat @ lock.recent)
        row.update(anchor_cos=a, recent_cos=b, combined_cos=0.45 * a + 0.55 * b)
    return row


def explain(decision, lock, rows):
    if decision == "PAUSED":
        return "PAUSED"
    if decision == "RESELECT":
        return "RESELECT"
    if decision == "MULTIPLE":
        return "MULTIPLE"
    if not rows:
        return "NO_TRACK"
    eligible = [x for x in rows if x["gate"] == "ELIGIBLE"]
    if not eligible:
        return rows[0]["gate"] if len(rows) == 1 else "NO_ELIGIBLE"
    if decision == "UNCERTAIN":
        return "AMBIGUOUS"
    if decision == "CONFIRM":
        return "CONFIRMING"
    if decision == "LOST" and all("combined_cos" in x for x in eligible):
        best = max(eligible, key=lambda x: x["combined_cos"])
        if best["anchor_cos"] < lock.cfg["same_id_min_cos"]:
            return "LOW_ANCHOR"
        if best["combined_cos"] < lock.cfg["same_id_min_cos"]:
            return "LOW_COMBINED"
        if best["combined_cos"] < lock.cfg["recover_min_cos"]:
            return "LOW_RECOVERY_SCORE"
    return decision
