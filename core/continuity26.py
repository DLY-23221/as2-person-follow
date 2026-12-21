"""Identity-only decisions. Never synthesize detections, depth, ground or motion."""

from identity43 import overlap
from scene55 import box_ok, cos, finite, separated, vision_reason


class Continuity:
    def __init__(self):
        self.last = None

    def inspect(self, r):
        prev, self.last = self.last, None
        info = r.get("identity") or {}
        tid = info.get("prior_id")
        if type(tid) is not int or tid < 1 or r.get("track_ids", []).count(tid) != 1:
            return
        matches = [p for p in info.get("candidates", []) if p.get("id") == tid]
        if len(matches) != 1:
            return
        p = matches[0]
        b = p.get("box")
        if not (
            p.get("gate") == "ELIGIBLE"
            and box_ok(b)
            and finite(p.get("confidence"))
            and p["confidence"] >= 0.65
            and all(cos(p.get(k)) for k in ("combined_cos", "anchor_cos", "recent_cos"))
        ):
            return
        curr = (r["task"], tid, r["seq"], r["t_s"], b)
        linked = bool(
            prev
            and prev[:2] == curr[:2]
            and prev[2] + 1 == curr[2]
            and 0.04 <= curr[3] - prev[3] <= 0.165
            and overlap(prev[4], b) >= 0.65
        )
        check = r.get("identity_check")
        if check in ("SINGLE", "DISTINCT") and r.get("target_id") == tid and r.get("state") == "TRACK":
            self.last = curr
            return
        if not linked:
            return
        if check == "TARGET_OVERLAP" and r.get("target_id") == tid:
            # Only disregard a small untracked, appearance-incompatible inner proposal
            # or a separate box in the old padding. All original ReID gates still apply.
            if any(x["relation"] in ("FOREGROUND", "UNRESOLVED")
                   for x in r.get("people39",{}).get("others",())):
                return
            note = []
            if vision_reason(r, review26=note) == "DISTINCT" and note:
                r["identity_check"] = "DISTINCT"
                r["scene26"] = note
                self.last = curr
            return
        if check not in ("LOST", "CONFIRM", "REBOUND") or check != r.get("state"):
            return
        if (
            r.get("target_id") not in (None, tid)
            or not finite(info.get("last_seen_age_s"))
            or not 0 < info["last_seen_age_s"] <= 1.05
        ):
            return
        if info.get("reason") not in ("LOW_ANCHOR", "LOW_RECOVERY_SCORE", "CONFIRMING", "ACCEPTED"):
            return
        if p["combined_cos"] < 0.55 or p["recent_cos"] < 0.62 or p["anchor_cos"] < 0.42:
            return
        if any(
            not cos(other.get("combined_cos")) or p["combined_cos"] - other["combined_cos"] < 0.20
            for other in info["candidates"]
            if other["id"] != tid
        ):
            return
        raw = (r.get("overlap_review") or {}).get("raw", [])
        if r.get("detector_count") != 1:
            if (
                not raw
                or len(raw) != r.get("detector_count")
                or sum(d.get("track_id") == tid and d.get("box") == b for d in raw) != 1
            ):
                return
            if any(
                not box_ok(d.get("box")) or not separated(b, d["box"])
                for d in raw
                if d.get("track_id") != tid
            ):
                return
        elif r.get("track_ids") != [tid]:
            return
        # Retain the session only. LOST/CONFIRM never supply a control target.
        self.last = curr
        r["review_id26"] = tid


def paused_packet(r, p, issue):
    tid = r.get("review_id26")
    if (
        tid is not None
        and not issue
        and not p["valid"]
        and p["why"] in ("LOST", "CONFIRM", "REBOUND")
        and p["cmd"] == [0.0, 0.0, 0.0]
        and p["track"] in (None, tid)
        and 0 <= p["gap_ms"] <= 50
    ):
        p.update(track=tid, review26=p["why"], why="REID_RECHECK")
