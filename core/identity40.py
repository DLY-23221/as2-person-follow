"""Separate a contiguous observation from a lost-track recovery.

Only per-frame numeric scores and metadata enter this module. Motion still
requires scene review, fresh metric depth, the planner and the supervisor.
"""
from identity43 import overlap
from scene55 import box_ok, cos, finite


def sample(task, seq, t, tid, box):
    if (type(seq) is not int or type(task) is not int or type(tid) is not int
            or tid <= 0 or not finite(t) or not box_ok(box)):
        return None
    return (task, seq, t, tid, tuple(box))


def assess(last, current, candidates, cfg):
    """Use the same adjacent-scan and IoU criteria as continuity26."""
    out = dict(linked=False, continuation=False, reason="NO_PREVIOUS")
    if last is None or current is None:
        return out
    task, seq, t, tid, b = current
    dt = t - last[2]
    if (task != last[0] or tid != last[3] or seq != last[1]+1 or not .04 <= dt <= .165):
        return dict(out,reason="DISCONTINUITY")
    iou = overlap(b, last[4])
    out.update(iou=round(iou,6),dt_s=round(dt,6))
    if iou < .65:
        return dict(out,reason="BOX_JUMP")
    rows = [p for p in candidates if p.get("gate") in ("ELIGIBLE","NO_MASK")]
    same = [p for p in rows if p.get("id")==tid]
    if len(same)!=1 or same[0]["gate"]!="ELIGIBLE" or tuple(same[0]["box"])!=b:
        return dict(out,reason="NO_SAME_TRACK")
    p = same[0]
    if (not all(cos(p.get(k)) for k in ("recent_cos","anchor_cos","combined_cos"))
            or not all(cos(q.get("combined_cos")) for q in rows)):
        return dict(out,reason="INVALID_FEATURE")
    out["linked"] = True
    margin = cfg["recover_margin"]
    if any(p["combined_cos"]-q["combined_cos"] < margin for q in rows if q["id"] != tid):
        return dict(out,reason="COMPETING_ID")
    floor = cfg["same_id_min_cos"]
    # The long-term reference still contributes to the combined score.
    # A low initial-view score alone is no longer grounds for losing a track.
    if min(p["recent_cos"],p["combined_cos"]) < floor:
        return dict(out,reason="LOW_APPEARANCE")
    return dict(out,continuation=True,reason="CONTINUOUS",track=tid,
                weak_initial=p["anchor_cos"] < floor)
