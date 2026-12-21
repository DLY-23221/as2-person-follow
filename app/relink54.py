"""A new upper-body track is a hypothesis, never a new observation by itself."""

from visual53 import top_overlap, shorter, separate
from scene55 import box_ok
import math


def find_candidate(row, prior, box):
    people = row["identity"]["candidates"]
    if not box_ok(box) or any(q["id"] == prior for q in people):
        return None
    options = [
        q
        for q in people
        if q["gate"] == "ELIGIBLE"
        and box_ok(q["box"])
        and shorter(box, q["box"])
        and top_overlap(box, q["box"]) >= 0.65
    ]
    if len(options) != 1:
        return None
    q = options[0]
    return dict(
        old=int(prior),
        candidate=q["id"],
        top_iou=round(top_overlap(box, q["box"]), 4),
        isolated=separate(row, q["id"], q["box"]),
    )


class Votes:
    def __init__(self):
        self.last = None
        self.count = 0

    def accept(self, key, seq, t, xy):
        if self.last:
            old, n, then, prev = self.last
            if (
                key != old
                or seq != n + 1
                or not 0.04 <= t - then <= 0.165
                or math.dist(prev, xy) > 0.22
            ):
                self.count = 0
        self.last = key, seq, t, xy
        self.count += 1
        return self.count


class BoxAudit:
    """Replay missing masks as missing; never generate an identity acceptance."""

    def __init__(self):
        self.ref = None

    def step(self, r):
        k = r.get("task")
        if (
            r.get("target_id")
            and r.get("state") == "TRACK"
            and r.get("status") == "OK"
            and r.get("identity_check") in ("SINGLE", "DISTINCT")
            and not (r.get("visual53") or {}).get("partial")
        ):
            self.ref = k, r["target_id"], r["box"]
        if (
            not self.ref
            or self.ref[0] != k
            or r.get("target_id")
            or r.get("state") not in ("LOST", "UNCERTAIN", "CONFIRM")
        ):
            return None
        if r["identity"].get("prior_id") != self.ref[1]:
            return None
        m = find_candidate(r, self.ref[1], self.ref[2])
        if m:
            m["result"] = "NEED_CURRENT_MASK" if m["isolated"] else "BOX_CONFLICT"
        return m
