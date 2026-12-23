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


def extended_mask64(box, det):
    """A vertically extended proposal must contain almost the full target mask."""
    iou, inside = det.get("mask_iou63"), det.get("mask_inside64")
    if not (finite(iou) and finite(inside) and .50 <= iou <= inside <= 1.):
        return False
    # I / target_area from I / union and I / other_area, also on old traces.
    coverage = 1. / (1. / iou - 1. / inside + 1.)
    x, y, right, bottom = box
    a, b, c, d = det["box"]
    return (coverage >= .96 and abs(b-y) <= .05*(bottom-y) and d > bottom
            and max(abs(a-x), abs(c-right)) <= .10*(right-x))


def vision_reason(r, *, historical=False, review26=None, resolved39=(), duplicates=None,
                  measured_iou=0.):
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
        # A second, weak segmentation of the same silhouette. Still check
        # every other tracked and untracked rival below, including bystanders.
        if (duplicates is not None and not historical and measured_iou >= .75
                and (r.get("people39") or {}).get("reason") == "NO_UNIQUE_TARGET"
                and j not in mapped and d.get("track_id") is None
                and d["confidence"] < min(.40, r["conf"])
                and score >= .50 and target["recent_cos"] >= .50
                and overlap(box, d["box"]) > .5
                and cos(d.get("target_cos")) and cos(d.get("score"))
                and ((finite(d.get("mask_iou63")) and .80 <= d["mask_iou63"] <= 1.
                      and d["target_cos"] >= .85 and abs(score - d["score"]) < MARGIN)
                     or (continuous and measured_iou >= .85 and score >= .85
                         and d["confidence"] < .25 and max(d["score"], d["target_cos"]) <= .45
                         and extended_mask64(box, d)))):
            duplicates.append(j)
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
            and overlap(box, d["box"]) > 0.5
            and (score - d["score"] >= MARGIN or (
                # Nearly identical masks can give the very same ReID score.
                # Never use cached cosine alone to infer a duplicate.
                r.get("status") == "OK" and d["confidence"] < .40
                and finite(link.get("iou")) and link["iou"] >= .65
                and finite(d.get("mask_iou63")) and .85 <= d["mask_iou63"] <= 1.
                and d["target_cos"] >= .85 and abs(score - d["score"]) < MARGIN
            ))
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


def measure_duplicate_masks(r, masks):
    """Measure live mask support for duplicates and weak upper-body fragments."""
    from identity43 import overlap
    import numpy as np

    raw = (r.get("overlap_review") or {}).get("raw", [])
    if len(masks) != len(raw) or r.get("status") != "OK":
        return
    targets = [i for i, d in enumerate(raw) if d.get("track_id") == r.get("target_id")]
    if len(targets) != 1:
        return
    idx = targets[0]
    box = raw[idx]["box"]
    for j, d in enumerate(raw):
        if j == idx or not box_ok(d.get("box")):
            continue
        other = d["box"]
        duplicate = d.get("track_id") is None and overlap(box, other) > .5
        if not duplicate and not (finite(d.get("confidence")) and d["confidence"] < .4
                                  and overlap(box, other) > .12):
            continue
        x, y = min(box[0], other[0]), min(box[1], other[1])
        u, v = max(box[2], other[2]), max(box[3], other[3])
        a, b = masks[idx][y:v, x:u] > 0, masks[j][y:v, x:u] > 0
        joint = np.count_nonzero(a & b)
        d["mask_inside64"] = float(joint / max(1, np.count_nonzero(b)))
        if duplicate:
            d["mask_iou63"] = float(joint / max(1, np.count_nonzero(a | b)))


def distinct_side64(target, other, box, det):
    """Separate identities at similar range using exclusive torso returns.

    This is not a clearance decision. Both sets of returns stay in the map.
    """
    if (other.get("status") != "OK" or det.get("track_id") is not None
            or det["confidence"] >= .25 or target.get("support", 0) < 100
            or other.get("support", 0) < 25
            or not all(finite(q.get(k)) for q in (target, other)
                       for k in ("x_m", "y_m", "lo_m", "hi_m"))):
        return False
    x, y = target["x_m"], target["y_m"]
    u, v = other["x_m"], other["y_m"]
    a, _, c, _ = det["box"]
    # Image x increases rightwards, body y leftwards.
    cross = x*v - y*u
    side = c <= box[0]+.35*(box[2]-box[0]) if cross > 0 else a >= box[2]-.35*(box[2]-box[0])
    return (side and min(target["lo_m"], other["lo_m"]) >= 2.
            and target["lo_m"] <= x <= target["hi_m"]
            and other["lo_m"] <= u <= other["hi_m"]
            and other["lo_m"] >= target["lo_m"]-.10 and abs(x-u) <= .15
            and abs(cross) >= .20*math.hypot(x, y))


def resolve_small(r, measured_iou=0.):
    """Recheck peripheral low-score fragments without changing lidar or masks."""
    from scene55 import vision_reason as recheck
    from tune63 import TARGET_CONF

    if r.get("identity_check") != "TARGET_OVERLAP" or r.get("status") != "OK":
        return False
    depth = r.get("people39") or {}
    link = (r.get("identity") or {}).get("trajectory40") or {}
    box = r.get("box")
    linked = (link.get("used") and link.get("continuation")
              and link.get("track") == r.get("target_id") and finite(link.get("iou")))
    iou = link["iou"] if linked else measured_iou
    if (not box_ok(box) or depth.get("reason") or depth.get("target", {}).get("support", 0) < 25
            or iou < .65):
        return False
    raw = (r.get("overlap_review") or {}).get("raw", [])
    x, y, right, bottom = box
    height = bottom - y
    center = (x + right) / 2
    resolved, small, lateral = set(), [], []
    for other in depth.get("others", []):
        j = other.get("index")
        if type(j) is not int or not 0 <= j < len(raw):
            return False
        if other.get("relation") in ("BEHIND", "LATERAL"):
            resolved.add(j)
            continue
        q = raw[j]
        if (not box_ok(q.get("box"))
                or not finite(q.get("confidence")) or not 0 < q["confidence"] <= 1.
                or not all(cos(q.get(k)) and q[k] <= .30 for k in ("target_cos", "score"))):
            return False
        # A stable full-body track can have another numbered box at knee
        # height. Do not let a dissimilar lower-side crop take over the scan.
        a, b, c, d = q["box"]
        if (measured_iou >= .85 and r.get("conf", 0) >= .75
                and depth["target"]["support"] >= 100
                and other.get("relation") == "NO_SEPARATE_DEPTH"
                and other.get("status") == "INSUFFICIENT_UNIQUE"
                and 0 <= other.get("support",25) < 25
                and q["confidence"] < .55 and max(q["target_cos"], q["score"]) <= .18
                and b >= y + .48*height and d <= bottom and d-b <= .42*height
                and (c <= x+.34*(right-x) or a >= right-.34*(right-x))):
            resolved.add(j)
            lateral.append(j)
            continue
        if q["confidence"] >= TARGET_CONF:
            return False
        if (linked and iou >= .75 and other.get("relation") == "UNRESOLVED"
                and distinct_side64(depth["target"], other, box, q)):
            resolved.add(j)
            lateral.append(j)
            continue
        if other.get("relation") != "NO_SEPARATE_DEPTH":
            return False
        area = (c-a)*(d-b)
        inside = max(0, min(c, right)-max(a, x))*max(0, min(d, bottom)-max(b, y))
        sparse = other.get("status") in ("SPARSE", "SMALL")
        if not sparse and not (other.get("status") == "INSUFFICIENT_UNIQUE"
                               and 0 <= other.get("support", 25) < 25):
            return False
        lower_side = (iou >= .75 and depth["target"]["support"] >= 100
                      and b >= y + .50*height and d-b <= .32*height
                      and (c <= x + .28*(right-x) or a >= right - .28*(right-x))
                      and inside <= .08*(right-x)*height and area <= .12*(right-x)*height)
        if sparse and not lower_side:
            return False
        contained = d-b <= .22*height and area <= .08*(right-x)*height and inside >= .8*area
        # A weak detection outside the torso may graze the silhouette.
        # Keep all lidar points, and still score every other candidate.
        peripheral = ((c <= x + .19*(right-x) or a >= right - .19*(right-x))
                      and d-b <= .50*height and inside <= .08*(right-x)*height
                      and inside <= .40*area)
        # A weak upper-body split can have its own tracker ID. Require
        # almost complete mask inclusion and no independent depth layer.
        upper = (a <= center <= c and b <= y + .10*height and d <= y + .50*height
                 and inside >= .90*area and q["confidence"] < r.get("conf", 0)
                 and finite(q.get("mask_inside64")) and .95 <= q["mask_inside64"] <= 1.
                 and depth["target"]["support"] >= 100 and iou >= .75)
        if not upper and (a <= center <= c or not (contained or peripheral or lower_side)):
            return False
        resolved.add(j)
        small.append(j)
    if not (small or lateral) or recheck(r, resolved39=resolved) != "DISTINCT":
        return False
    r["identity_check"] = "DISTINCT"
    r["edge60"] = dict(previous="TARGET_OVERLAP", result="DISTINCT", small63=small,
                       iou=iou, count=len(small)+len(lateral), lateral64=lateral, duplicates=[])
    return True


class EdgeReview:
    def __init__(self):
        self.prev = None
        self.measured = None

    def measured_overlap(self, r):
        """One-frame geometry only. Never feed a disputed appearance back to ReID."""
        from identity43 import overlap
        from tune63 import TARGET_CONF
        prev, self.measured = self.measured, None
        ident = r.get("identity") or {}
        link = ident.get("trajectory40") or {}
        key = (r.get("task"), r.get("target_id"), (r.get("path") or {}).get("map47", {}).get("epoch"))
        if (r.get("state") != "TRACK" or r.get("status") != "OK" or not box_ok(r.get("box"))
                or not key[1] or ident.get("prior_id") != key[1] or ident.get("reason") != "ACCEPTED"
                or type(r.get("seq")) is not int or not finite(r.get("conf")) or r["conf"] < TARGET_CONF
                or not all(finite(r.get(k)) for k in ("t_s", "x_m", "y_m"))
                or any(o.get("relation") in ("FOREGROUND", "UNRESOLVED")
                       for o in (r.get("people39") or {}).get("others", []))):
            return 0.
        self.measured = key, r["seq"], r["t_s"], r["box"], r["x_m"], r["y_m"]
        if (not prev or prev[0] != key or r["seq"] != prev[1]+1
                or link.get("reason") not in ("NO_PREVIOUS", "CONTINUOUS")):
            return 0.
        dt = r["t_s"] - prev[2]
        if not .04 <= dt <= .165 or math.hypot(r["x_m"]-prev[4], r["y_m"]-prev[5]) > .22+2.3*dt:
            return 0.
        iou = overlap(r["box"], prev[3])
        return iou if iou >= .75 else 0.

    def apply(self, r):
        from identity43 import overlap
        from scene55 import separated as old_gap

        prev, self.prev = self.prev, None
        measured = self.measured_overlap(r)
        box = r.get("box")
        key = r.get("task"), r.get("target_id")
        if r.get("state") != "TRACK" or not box_ok(box) or not key[1]:
            return
        if r.get("identity_check") in ("DISTINCT", "SINGLE") or resolve_small(r, measured):
            self.prev = (key, r["t_s"], box)
            return
        if (r.get("identity_check") == "TARGET_OVERLAP" and measured
                and (r.get("people39") or {}).get("reason") == "NO_UNIQUE_TARGET"):
            duplicates = []
            if (vision_reason(r, duplicates=duplicates, measured_iou=measured) == "DISTINCT"
                    and duplicates):
                r["edge60"] = dict(previous="TARGET_OVERLAP", result="DISTINCT",
                                   iou=round(measured, 4), count=0, duplicates=duplicates)
                r["identity_check"] = "DISTINCT"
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
