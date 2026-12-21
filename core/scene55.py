"""Score all additional detections for identity conflicts. No clearance decisions here."""

from __future__ import annotations
import math


MIN_ID = 0.46
MARGIN = 0.10
SIMILAR = 0.76


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def cos(x):
    return finite(x) and -1.001 <= x <= 1.001


def box_ok(b):
    return (
        isinstance(b, (list, tuple))
        and len(b) == 4
        and all(finite(x) for x in b)
        and (0 <= b[0] < b[2] <= 1920 and 0 <= b[1] < b[3] <= 1080)
    )


def separated(a, b):
    # Leave a small band around the subject. Do not classify touching boxes as clear.
    pad = max(4.0, 0.10 * (a[2] - a[0]))
    return b[2] < a[0] - pad or b[0] > a[2] + pad or b[3] < a[1] - pad or b[1] > a[3] + pad


def annotate(vision, target, anchor, recent):
    """Store only scalar comparisons for the raw boxes. No images or embeddings in reports."""
    review = vision.overlap_review
    features = getattr(vision, "scene_features", None)
    if not review or features is None or anchor is None or recent is None:
        return
    raw = review.get("raw", [])
    if len(features) != len(raw):
        return
    for f, det in zip(features, raw):
        det["target_cos"] = round(float(f @ target.feat), 5)
        det["score"] = round(float(0.45 * (f @ anchor) + 0.55 * (f @ recent)), 5)


def vision_reason(r, *, historical=False, review26=None, resolved39=()):
    """For a previously locked target only. Historical traces may lack raw embeddings."""
    n = r.get("detector_count")
    if type(n) is not int or n < 2:
        return "COUNT_INVALID"
    ident = r.get("identity") or {}
    tid = r.get("target_id")
    age = ident.get("last_seen_age_s")
    if (
        r.get("state") != "TRACK"
        or ident.get("reason") != "ACCEPTED"
        or type(tid) is not int
        or tid <= 0
        or ident.get("prior_id") != tid
        or ident.get("previous_state") not in ("LOCKED", "TRACK", "REBOUND")
        or not finite(age)
        or not 0 < age <= 0.22
    ):
        return "TARGET_UNCERTAIN"
    ids = r.get("track_ids") or []
    candidates = ident.get("candidates") or []
    raw = (r.get("overlap_review") or {}).get("raw", [])
    if (
        len(raw) != n
        or len(ids) > n
        or not all(type(i) is int and i > 0 for i in ids)
        or len(set(ids)) != len(ids)
        or ids.count(tid) != 1
        or len(candidates) != len(ids)
        or [p.get("id") for p in candidates] != ids
    ):
        return "TRACK_MAPPING"
    if not all(
        box_ok(d.get("box")) and finite(d.get("confidence")) and 0 < d["confidence"] <= 1 for d in raw
    ):
        return "BAD_BOX"
    target = candidates[ids.index(tid)]
    box = target.get("box")
    score = target.get("combined_cos")
    link = ident.get("trajectory40") or {}
    continuous = (not historical and link.get("used") is True
                  and link.get("track")==tid and link.get("continuation") is True)
    if (
        target.get("gate") != "ELIGIBLE"
        or box != r.get("box")
        or not box_ok(box)
        or not cos(score)
        or not cos(target.get("anchor_cos"))
        or not cos(target.get("recent_cos"))
        or score < MIN_ID
        or (target["recent_cos"] if continuous else target["anchor_cos"]) < MIN_ID
        or abs(score - 0.45 * target["anchor_cos"] - 0.55 * target["recent_cos"]) > 0.0001
    ):
        return "TARGET_UNCERTAIN"
    # For spatially verified continuity, a different initial view cannot
    # veto a strong current match a second time. Rival tests stay unchanged.
    ref = max(target["anchor_cos"],target["recent_cos"]) if continuous else target["anchor_cos"]
    review_score = max(score,target["recent_cos"]) if continuous else score
    mapped = {}
    for p in candidates:
        matches = [j for j, d in enumerate(raw) if d["box"] == p.get("box")]
        if len(matches) != 1 or matches[0] in mapped:
            return "TRACK_MAPPING"
        j = matches[0]
        if not historical and raw[j].get("track_id") != p["id"]:
            return "TRACK_MAPPING"
        mapped[j] = p
    ti = next(j for j, p in mapped.items() if p["id"] == tid)
    if not finite(r.get("conf")) or abs(raw[ti]["confidence"] - r["conf"]) > 0.001:
        return "TRACK_MAPPING"
    for j, d in enumerate(raw):
        if j == ti:
            continue
        if j in resolved39 and not historical:
            if review_score < .72 or ref < .60:
                return "TARGET_OVERLAP"
        elif not separated(box, d["box"]):
            if (
                review26 is None
                or historical
                or review_score < 0.72
                or ref < 0.60
                or not cos(d.get("target_cos"))
                or d["target_cos"] > 0.30
                or not cos(d.get("score"))
                or d["score"] > 0.30
            ):
                return "TARGET_OVERLAP"
            x, y, x2, y2 = d["box"]
            gap = max(x - box[2], box[0] - x2, y - box[3], box[1] - y2)
            area = (x2 - x) * (y2 - y) / ((box[2] - box[0]) * (box[3] - box[1]))
            if gap >= 4:
                review26.append("PADDING_ONLY")
            elif (
                j not in mapped
                and d.get("track_id") is None
                and area < 0.05
                and (y2 - y) < 0.22 * (box[3] - box[1])
                and d["confidence"] < 0.50
            ):
                review26.append("SMALL_DISTINCT")
            elif (
                j not in mapped
                and d.get("track_id") is None
                and d["confidence"] < 0.30
                and (x > (box[0] + box[2]) / 2 or x2 < (box[0] + box[2]) / 2)
                and area < 0.25
                and y2 - y < (box[3] - box[1]) / 2
            ):
                # Identity only. Requires tracked continuity and the anchor,
                # recent and rival checks above. Never remove any mask/depth.
                review26.append("WEAK_PERIPHERAL30")
            else:
                return "TARGET_OVERLAP"
        if not historical and j not in mapped and d.get("track_id") is not None:
            return "TRACK_MAPPING"
        p = mapped.get(j)
        if p is not None:
            rival = p.get("combined_cos")
            if not cos(rival):
                return "NO_REID_DATA"
            if score - rival < MARGIN:
                return "REID_AMBIGUOUS"
        c = d.get("target_cos")
        q = d.get("score")
        if historical and n == 2 and c is None:
            c = r["overlap_review"].get("pair_cos")
        if not cos(c):
            return "NO_REID_DATA"
        if c >= SIMILAR:
            return "REID_AMBIGUOUS"
        if not historical or q is not None:
            if not cos(q):
                return "NO_REID_DATA"
            if score - q < MARGIN:
                return "REID_AMBIGUOUS"

    return "DISTINCT"
