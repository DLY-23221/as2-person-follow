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
    # A weak, visually different neighbour confined to the periphery.
    edge = 0.10 * (a[2] - a[0])
    return b[2] <= a[0] + edge or b[0] >= a[2] - edge or b[3] <= a[1] or b[1] >= a[3]


def vision_reason(r, *, historical=False, review26=None, resolved39=(), duplicates=None):
    from identity43 import overlap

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
        box_ok(d.get("box"))
        and finite(d.get("confidence"))
        and 0 < d["confidence"] <= 1
        for d in raw
    ):
        return "BAD_BOX"
    target = candidates[ids.index(tid)]
    box = target.get("box")
    score = target.get("combined_cos")
    link = ident.get("trajectory40") or {}
    continuous = (
        not historical
        and link.get("used") is True
        and link.get("track") == tid
        and link.get("continuation") is True
    )
    if (
        target.get("gate") != "ELIGIBLE"
        or box != r.get("box")
        or not box_ok(box)
        or not cos(score)
        or not cos(target.get("anchor_cos"))
        or not cos(target.get("recent_cos"))
        or score < MIN_ID
        or (target["recent_cos"] if continuous else target["anchor_cos"]) < MIN_ID
        or abs(score - 0.45 * target["anchor_cos"] - 0.55 * target["recent_cos"])
        > 0.0001
    ):
        return "TARGET_UNCERTAIN"
    # For spatially verified continuity, a different initial view cannot
    # veto a strong current match a second time. Rival tests stay unchanged.
    ref = (
        max(target["anchor_cos"], target["recent_cos"])
        if continuous
        else target["anchor_cos"]
    )
    review_score = max(score, target["recent_cos"]) if continuous else score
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
        if (
            duplicates is not None
            and continuous
            and j not in mapped
            and d.get("track_id") is None
            and d["confidence"] <= r["conf"]
            and review_score >= 0.72
            and ref >= 0.60
            and cos(d.get("target_cos"))
            and d["target_cos"] >= 0.80
            and cos(d.get("score"))
            and score - d["score"] >= MARGIN
            and overlap(box, d["box"]) > 0.5
        ):
            duplicates.append(j)
            continue
        if j in resolved39 and not historical:
            if review_score < 0.72 or ref < 0.60:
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


def resolve_small(r):
    """Recheck peripheral low-score fragments without changing lidar or masks."""
    from scene55 import vision_reason as recheck
    from tune63 import TARGET_CONF

    if r.get("identity_check") != "TARGET_OVERLAP" or r.get("status") != "OK":
        return False
    depth = r.get("people39") or {}
    link = (r.get("identity") or {}).get("trajectory40") or {}
    box = r.get("box")
    if (not box_ok(box) or depth.get("reason") or depth.get("target", {}).get("support", 0) < 25
            or not link.get("used") or not link.get("continuation")
            or link.get("track") != r.get("target_id") or not finite(link.get("iou"))
            or link["iou"] < .65):
        return False
    raw = (r.get("overlap_review") or {}).get("raw", [])
    x, y, right, bottom = box
    height = bottom - y
    center = (x + right) / 2
    resolved, small = set(), []
    for other in depth.get("others", []):
        j = other.get("index")
        if type(j) is not int or not 0 <= j < len(raw):
            return False
        if other.get("relation") in ("BEHIND", "LATERAL"):
            resolved.add(j)
            continue
        q = raw[j]
        if (other.get("relation") != "NO_SEPARATE_DEPTH"
                or other.get("status") != "INSUFFICIENT_UNIQUE"
                or not 0 <= other.get("support", 25) < 25 or not box_ok(q.get("box"))
                or not finite(q.get("confidence")) or not 0 < q["confidence"] < TARGET_CONF
                or not all(cos(q.get(k)) and q[k] <= .30 for k in ("target_cos", "score"))):
            return False
        a, b, c, d = q["box"]
        area = (c-a)*(d-b)
        inside = max(0, min(c, right)-max(a, x))*max(0, min(d, bottom)-max(b, y))
        if (a <= center <= c or d-b > .22*height or area > .08*(right-x)*height
                or inside < .8*area):
            return False
        resolved.add(j)
        small.append(j)
    if not small or recheck(r, resolved39=resolved) != "DISTINCT":
        return False
    r["identity_check"] = "DISTINCT"
    r["edge60"] = dict(previous="TARGET_OVERLAP", result="DISTINCT", small63=small,
                       iou=link["iou"], count=len(small), duplicates=[])
    return True


class EdgeReview:
    def __init__(self):
        self.prev = None

    def apply(self, r):
        from identity43 import overlap
        from scene55 import separated as old_gap

        prev, self.prev = self.prev, None
        box = r.get("box")
        key = r.get("task"), r.get("target_id")
        if r.get("state") != "TRACK" or not box_ok(box) or not key[1]:
            return
        if r.get("identity_check") in ("DISTINCT", "SINGLE") or resolve_small(r):
            self.prev = (key, r["t_s"], box)
            return
        if r.get("identity_check") != "TARGET_OVERLAP" or not prev:
            return
        if (
            prev[0] != key
            or not 0 < r["t_s"] - prev[1] <= 0.22
            or overlap(box, prev[2]) < 0.65
        ):
            return
        if any(
            x.get("relation") in ("FOREGROUND", "UNRESOLVED")
            for x in (r.get("people39") or {}).get("others", [])
        ):
            return
        duplicates = []
        if vision_reason(r, duplicates=duplicates) != "DISTINCT":
            return
        if duplicates and (r.get("people39") or {}).get("reason") not in (None, "NO_UNIQUE_TARGET"):
            return
        rival = [
            d
            for index, d in enumerate(r["overlap_review"]["raw"])
            if index not in duplicates and d.get("track_id") != key[1] and not old_gap(box, d["box"])
        ]
        if not (rival or duplicates) or not all(
            d["target_cos"] <= 0.30 and d["score"] <= 0.30 and separated(box, d["box"])
            for d in rival
        ):
            return
        r["edge60"] = dict(
            previous="TARGET_OVERLAP",
            result="DISTINCT",
            iou=round(overlap(box, prev[2]), 4),
            count=len(rival),
            duplicates=duplicates,
        )
        r["identity_check"] = "DISTINCT"
        self.prev = (key, r["t_s"], box)
