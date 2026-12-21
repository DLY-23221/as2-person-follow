"""Continuity of the visible part of a selected track. No predicted boxes or depths."""

from identity43 import overlap
from scene55 import box_ok, separated

HOLD = ("PARTIAL", "REVIEW")


def top_overlap(a, b):
    h = min(a[3] - a[1], b[3] - b[1])
    return overlap([a[0], a[1], a[2], a[1] + h], [b[0], b[1], b[2], b[1] + h])


def shorter(a, b):
    return b[3] - b[1] < 0.65 * (a[3] - a[1]) and b[3] < a[3]


class Chain:
    def __init__(self):
        self.key = self.ref = self.last = None

    def sample(self, r, tid):
        if not self.last or self.key != (r.get("task"), tid):
            return None
        n, t, a = self.last
        if r["seq"] != n + 1 or not 0.04 <= r["t_s"] - t <= 0.165:
            return None
        same = [q for q in r["identity"]["candidates"] if q["id"] == tid]
        if len(same) != 1 or same[0].get("gate") != "ELIGIBLE":
            return None
        b = same[0].get("box")
        if not box_ok(b) or max(overlap(a, b), top_overlap(a, b)) < 0.65:
            return None
        return dict(
            id=tid,
            box=b,
            top_iou=round(top_overlap(a, b), 5),
            partial=shorter(self.ref, b),
        )

    def remember(self, r):
        tid = r.get("target_id")
        b = r.get("box")
        key = (r.get("task"), tid)
        if (
            not tid
            or not box_ok(b)
            or r.get("state") not in (*HOLD, "LOCKED", "TRACK", "REBOUND")
        ):
            self.__init__()
            return
        if self.key != key:
            self.__init__()
            self.key = key
        if self.ref is None or (
            r.get("state") == "TRACK"
            and r.get("status") == "OK"
            and r.get("identity_check") in ("SINGLE", "DISTINCT")
            and not (r.get("visual53") or {}).get("partial")
        ):
            self.ref = b
        self.last = (r["seq"], r["t_s"], b)

    def replay(self, r):
        """Recorded scores/boxes support only the visual decision, never new XYZ."""
        ident = r.get("identity") or {}
        if (
            not r.get("visual53")
            and r.get("state") in ("LOST", "CONFIRM", "UNCERTAIN")
            and r.get("target_id") is None
        ):
            m = self.sample(r, ident.get("prior_id"))
            if m:
                old = r["state"]
                label = (
                    "PARTIAL"
                    if m["partial"]
                    and old != "UNCERTAIN"
                    and separate(r, m["id"], m["box"])
                    else "REVIEW"
                )
                r.update(
                    target_id=m["id"],
                    box=m["box"],
                    state=label,
                    identity_check=label,
                    status="NO_CURRENT_FIX",
                    visual53=dict(m, source="BOX_REPLAY", before=old),
                )
                for k in ("range_m", "x_m", "y_m", "bearing_deg", "support"):
                    r.pop(k, None)
        self.remember(r)


def separate(r, tid, box):
    rows = r["identity"]["candidates"]
    if r["detector_count"] == 1:
        return len(rows) == 1 and rows[0]["id"] == tid
    raw = (r.get("overlap_review") or {}).get("raw", [])
    return (
        len(raw) == r["detector_count"]
        and sum(q.get("track_id") == tid for q in raw) == 1
        and all(
            box_ok(q.get("box"))
            and (
                q["box"] == box
                if q.get("track_id") == tid
                else separated(box, q["box"])
            )
            for q in raw
        )
    )
