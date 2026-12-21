"""Bounded, opt-in yaw-only scan. A direction cue is never a target measurement."""

import math

from limits6 import number

WAIT = 0.6
SPEED = 0.18
SPAN = math.radians(65)
NEAR_SPEED=.07
NEAR_SPAN=math.radians(25)

def scan_style(p):
    if p["why"]=="AT_DISTANCE" or p["distance"]<=p["goal"]+.055:
        return "HOLD"
    return "NEAR" if p["distance"]<1.5 else "FAR"

def span(q):
    return NEAR_SPAN if q.get("style")=="NEAR" else SPAN
LIFETIME = 24.0
LABELS = ("SEARCH_LEFT", "SEARCH_RIGHT")


def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


def valid_turn(p):
    q = p.get("search43")
    cmd = p.get("cmd")
    if not isinstance(q, dict) or not isinstance(cmd, list) or len(cmd) != 3:
        return False
    if not all(number(v) for v in cmd):
        return False
    w = cmd[2]
    if not (
        p.get("valid") is True
        and p.get("trial37") is None
        and all(type(p.get(k)) is int and p[k] > 0 for k in ("task", "track", "seq", "stamp"))
        and all(number(p.get(k)) for k in ("t", "gap_ms", "goal", "reach"))
        and 0 <= p["gap_ms"] <= 50
        and 0.86 <= p["goal"] <= 3
        and (p["goal"] < 1.5) == (p.get("close24") is True)
        and p.get("distance") is None
        and p.get("error_px") is None
        and p.get("sweep17") == "CLEAR"
        and p.get("checked") == cmd
        and p["reach"] == 0
        and p.get("route") == "SCAN_IN_PLACE"
        and cmd[:2] == [0.0, 0.0]
        and q.get("style") in ("NEAR","FAR")
        and abs(w) == (NEAR_SPEED if q["style"]=="NEAR" else SPEED)
        and p.get("why") == LABELS[int(w < 0)]
        and type(q.get("ref")) is int
        and 0 < q["ref"] < p["seq"]
        and all(number(q.get(k)) for k in ("age", "offset", "first", "heading"))
        and WAIT <= q["age"] < LIFETIME
        and q["first"] in (-1, 1)
        and abs(q["offset"]) <= span(q) + 0.12
        and q.get("leg") in ("OUT", "BACK")
    ):
        return False
    direction = q["first"] * (1 if q["leg"] == "OUT" else -1)
    return direction * w > 0 and direction * q["offset"] < span(q)


class Search:
    def __init__(self, cfg):
        self.cfg = cfg["target"]
        self.ref = None

    def remember(self, r, p):
        # Only commit a fresh, fully checked follow plan. An old range never
        # serves as clearance for a scan or gets included in a yaw request.
        if (
            "search43" in p or "yaw44" in p
            or not p["valid"]
            or r["state"] != "TRACK"
            or r["identity_check"] not in ("SINGLE", "DISTINCT")
        ):
            return
        self.style=scan_style(p)
        self.goal=p['goal']
        if not self.ref or self.ref[:2] != (p["task"], p["track"]) or self.ref[2] + 1 != p["seq"]:
            self.velocity = 0.0
        self.ref = (p["task"], p["track"], p["seq"], r["t_s"])
        self.last_px = p["error_px"]
        self.origin = self.empty = None
        self.done = False
        self.leg = "OUT"

    def inspect(self, r, world):
        if not self.ref:
            return None
        task, tid, ref, t0 = self.ref
        t = r["t_s"]
        state = r["state"]
        if (
            task != r["task"]
            or r.get("target_id") not in (None, tid)
            or state not in ("TRACK", "LOST", "UNCERTAIN", "CONFIRM", "REBOUND")
            or r.get("identity", {}).get("prior_id") != tid
        ):
            self.ref = None
            return None
        if state == "TRACK":
            self.empty = None
            if number(r.get("x_m")) and r["x_m"]<1.5:
                if self.style=="FAR" or r["x_m"]<=self.goal+.055:
                    # An invalid close frame cannot inherit a faster, farther turn.
                    self.style="HOLD"
            if r.get("box") and r.get("identity_check") in ("SINGLE", "DISTINCT"):
                self.hint(r["box"],r.get("aim44"))
            return None
        note = r["seek43"] = {"prior_id": tid, "ref": ref, "phase": "REVIEW", "age_s": round(t - t0, 3)}
        candidates = r["identity"].get("candidates", [])
        same = next((c for c in candidates if c.get("id") == tid), None)
        if same is not None and same.get("box") and self.origin is None:
            self.hint(same["box"])
        # Do not sweep past an in-frame suspect or an unresolved detection.
        # A well separated poor match with a different ID needn't veto a scan.
        count = r.get("detector_count")
        if (
            state != "LOST"
            or r.get("identity_check") != "LOST"
            or r.get("target_id") is not None
            or count != len(candidates)
            or same is not None
            or r.get("api_error")
            or any(
                c.get("gate") != "ELIGIBLE"
                or not number(c.get("combined_cos"))
                or c["combined_cos"] >= self.cfg["same_id_min_cos"]
                for c in candidates
            )
        ):
            self.empty = None
            return None
        note.update(style=self.style)
        if self.style=="HOLD":
            note.update(phase="WAIT_CLEAR")
            self.empty=None
            return None
        if self.done or t - t0 >= LIFETIME:
            self.done = True
            note.update(phase="WAIT_RETURN")
            return None
        diag = world.diag if world is not None else {}
        odom = diag.get("odom30")
        if (
            not diag.get("strict32")
            or not diag.get("registered")
            or (diag.get("evidence19") or {}).get("status") != "OK"
            or odom is None
            or len(odom) != 3
            or not number(odom[2])
            or not number(r.get("gap_ms"))
            or not 0 <= r["gap_ms"] <= 50
        ):
            self.empty = None
            note.update(phase="WAIT_DATA")
            return None
        if self.empty is None or r["seq"] != self.empty[1] + 1 or not 0 < t - self.empty[2] <= 0.165:
            self.empty = (t, r["seq"], t)
        since = self.empty[0]
        self.empty = (since, r["seq"], t)
        if t - since < WAIT:
            note.update(phase="WAIT_LOSS")
            return None
        yaw = odom[2]
        if self.origin is None:
            # Project the last short image displacement; x image right is negative yaw.
            hint = self.last_px + 3 * self.velocity
            self.first = 1 if hint >= 0 else -1
            self.origin = yaw
        offset = wrap(yaw - self.origin)
        note.update(angle_deg=round(math.degrees(offset), 2), first=self.first)
        limit=span(note)
        if abs(offset) > limit + 0.12 or self.leg == "BACK" and self.first * offset <= -limit:
            self.done = True
            note.update(phase="WAIT_RETURN")
            return None
        if self.leg == "OUT" and self.first * offset >= limit:
            self.leg = "BACK"
            self.empty = None
            note.update(phase="REVERSE")
            return None
        direction = self.first * (1 if self.leg == "OUT" else -1)
        note.update(phase=LABELS[int(direction < 0)])
        return {
            "style":self.style,
            "ref": ref,
            "age": t - t0,
            "offset": offset,
            "heading": yaw,
            "first": self.first,
            "leg": self.leg,
        }

    def hint(self, box, aim=None):
        px = 960.0 - (aim["u"] if aim else (box[0] + box[2]) * 0.5)
        self.velocity = 0.5 * self.velocity + 0.5 * (px - self.last_px)
        self.last_px = px


def propose(p, q, tid):
    sign = q["first"] * (1 if q["leg"] == "OUT" else -1)
    p.update(
        valid=True,
        track=tid,
        close24=p["goal"] < 1.5,
        cmd=[0.0, 0.0, sign * (NEAR_SPEED if q["style"]=="NEAR" else SPEED)],
        why=LABELS[int(sign < 0)],
        route="SCAN_IN_PLACE",
        search43=q,
    )
