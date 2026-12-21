"""Independent remeasurement of an already selected, continuously visible ID."""

import math
from relink54 import Votes
from scene55 import separated, box_ok, finite
from visual53 import separate, top_overlap


def isolated(row, tid, box, eligible):
    if separate(row, tid, box):
        return True
    raw = (row.get("overlap_review") or {}).get("raw", [])
    if (
        len(raw) != row.get("detector_count")
        or sum(q.get("track_id") == tid for q in raw) != 1
    ):
        return False
    weak = []
    for q in raw:
        b = q.get("box")
        if not box_ok(b):
            return False
        if q.get("track_id") == tid:
            if list(b) != list(box):
                return False
            continue
        if separated(box, b):
            continue
        # Only allow a secondary, untracked, low-confidence extension of this torso
        # to proceed to appearance + metric checks. Never discard a competing track.
        conf = q.get("confidence")
        if (
            q.get("track_id") is not None
            or not finite(conf)
            or not 0 <= conf < eligible
            or b[3] <= box[3]
            or top_overlap(box, b) < 0.90
        ):
            return False
        weak.append(conf)
    if not weak:
        return False
    row.setdefault("resume55", {})["weak_extensions"] = weak
    return True


class Fresh:
    def __init__(self):
        self.votes = Votes()

    def check(self, row, t, previous, frames):
        xy = (row["x_m"], row["y_m"])
        dt = t - previous[0]
        delta = math.dist(xy, previous[1:3])
        note = row.setdefault("resume55", {})
        note.update(age=round(dt, 4), delta=round(delta, 4), observed_xy=list(xy))
        if not (dt > 0 and math.isfinite(dt) and math.isfinite(delta)):
            self.votes = Votes()
            return "INVALID_DEPTH_TIME"
        if dt < 0.65:
            self.votes = Votes()
            return "OK" if delta <= 0.22 + 2.3 * dt else "DEPTH_DISCONTINUITY"
        # Never grow the admissible displacement with the length of the blackout.
        # Check the old position only for consistency; it never supplies current XY.
        if delta > 0.22:
            self.votes = Votes()
            return "DEPTH_CHANGED"
        n = self.votes.accept((row["task"], row["target_id"]), row["seq"], t, xy)
        note["votes"] = n
        if n < frames:
            return "DEPTH_REBUILD"
        self.votes = Votes()
        return "DEPTH_RESTORED"


class Audit:
    """R6.54 dropped the common XYZ on hold. Use the first recorded projection as an explicit proxy."""

    def __init__(self):
        self.fresh = Fresh()
        self.key = self.last = None

    def apply(self, r):
        from person53 import observation

        key = (r["task"], r.get("target_id"))
        if self.key != key:
            self.__init__()
            self.key = key
        if r["state"] == "TRACK" and r["status"] == "OK":
            self.last = (r["t_s"], r["x_m"], r["y_m"])
            self.fresh = Fresh()
            return
        v = r.get("visual53") or {}
        if v.get("result") == "BOX_CONFLICT" and isolated(r, key[1], r["box"], 0.42):
            r["resume55"]["audit"] = "MISSING_APPEARANCE"
        if (
            not self.last
            or v.get("result") != "DEPTH_DISCONTINUITY"
            or v.get("depth_status") != "OK"
            or v.get("upper_cos", 0) < 0.76
            or r.get("CAD_Z90", {}).get("status") != "OK"
            or r.get("X_TEST", {}).get("status") != "OK"
            or r["follow6"]["why"] == "PROCESS_STALE"
        ):
            self.fresh = Fresh()
            return
        first = r["CAD_Z90"]
        q = dict(r, **{k: first[k] for k in ("x_m", "y_m", "range_m", "bearing_deg")})
        q.update(
            support=v["current_support"],
            state="TRACK",
            status="OK",
            identity_check="SINGLE" if r["detector_count"] == 1 else "DISTINCT",
            identity=dict(r["identity"], reason="ACCEPTED"),
        )
        verdict = observation(q, True)
        if verdict != "OK":
            self.fresh = Fresh()
            return
        res = self.fresh.check(q, r["t_s"], self.last, 3)
        r["resume55"] = dict(q["resume55"], audit="CAD_Z90_PROXY", result=res)
        if res in ("OK", "DEPTH_RESTORED"):
            self.last = (r["t_s"], q["x_m"], q["y_m"])
            for k in (
                "x_m",
                "y_m",
                "range_m",
                "bearing_deg",
                "status",
                "state",
                "identity_check",
                "support",
            ):
                r[k] = q[k]
