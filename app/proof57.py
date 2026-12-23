"""Extra actuator packet contract. Standard library only in the SDK process."""

from limits6 import number
import math
from tune63 import SIDE_SPEED, SIDE_PROBE, LOST_SCAN_W, TARGET_CONF
from tune63 import BYPASS_LIMIT, BYPASS_PROBE, BYPASS_SPEED
from tune63 import REVERSE_DISTANCE, REVERSE_PROBE, reverse_vx, reverse_reach


def tail_extent58(need):
    """Body half-length plus requested sweep and interpolation allowance, in cells."""
    return math.ceil((0.40 + need + 0.009) / 0.05)


def tail_coverage58(trail):
    """Only isolated gaps surrounded by supported cells inside the checked strip."""
    holes = trail.get("isolated58", [])
    gap = trail.get("gap_m")
    if not isinstance(holes, list) or not number(gap) or not 0 <= gap <= 0.125:
        return False
    need = trail.get("required_m")
    if not number(need) or not 0.04 <= need <= REVERSE_PROBE:
        return False
    extent = tail_extent58(need)
    if trail.get("covered") != (extent - 7) * 11 - len(holes) or bool(holes) != (gap > 0.075):
        return False
    seen = set()
    for cell in holes:
        if not isinstance(cell, list) or len(cell) != 2 or any(type(v) is not int for v in cell):
            return False
        forward, side = cell
        if not (-extent < forward < -8 and abs(side) < 5):
            return False
        if any(abs(forward - axis) <= 1 and abs(side - offset) <= 1 for axis, offset in seen):
            return False
        seen.add((forward, side))
    return True


def peripheral_boxes63(raw, tid, count):
    """Only small untracked edge detections can accompany a locked retreat."""
    if (type(count) is not int or count < 2 or not isinstance(raw, list)
            or len(raw) != count or not all(isinstance(d, dict) for d in raw)):
        return False
    targets = [d for d in raw if d.get("track_id") == tid]
    if len(targets) != 1:
        return False
    for det in raw:
        box = det.get("box")
        if (not isinstance(box, list) or len(box) != 4 or not all(map(number, box))
                or not 0 <= box[0] < box[2] <= 1920 or not 0 <= box[1] < box[3] <= 1080
                or not number(det.get("confidence")) or not 0 < det["confidence"] <= 1):
            return False
    target = targets[0]
    if target["confidence"] < TARGET_CONF:
        return False
    x, y, right, bottom = target["box"]
    w, h = right-x, bottom-y
    for det in raw:
        if det is target:
            continue
        a, b, c, d = det["box"]
        if (det.get("track_id") is not None or det["confidence"] >= TARGET_CONF
                or d-b > .25*h or (d-b)*(c-a) > .15*w*h
                or (a < right - .10*w and c > x + .10*w)):
            return False
    return True


def weak_search_boxes(raw, count):
    """Small, low-confidence detections can never authorize forward travel."""
    if type(count) is not int or not 1 <= count <= 6 or not isinstance(raw, list) or len(raw) != count:
        return False
    for d in raw:
        b = d.get("box") if isinstance(d, dict) else None
        if (not isinstance(b, list) or len(b) != 4 or not all(map(number, b))
                or not number(d.get("confidence")) or not 0 < d["confidence"] < TARGET_CONF
                or not (0 <= b[0] < b[2] <= 1920 and 0 <= b[1] < b[3] <= 1080)
                or b[2]-b[0] > 160 or b[3]-b[1] > 160):
            return False
    return True


def tiny_other64(candidate, target):
    """Evidence for continuing a locked search retreat only."""
    if not isinstance(candidate, dict):
        return False
    b = candidate.get("box")
    return (type(candidate.get("id")) is int and candidate["id"] > 0 and candidate["id"] != target
            and candidate.get("gate") in ("SHORT_BOX", "ELIGIBLE")
            and number(candidate.get("confidence")) and 0 < candidate["confidence"] <= 1
            and number(candidate.get("recent_cos")) and -1.001 <= candidate["recent_cos"] <= .20
            and isinstance(b, list) and len(b) == 4 and all(map(number, b))
            and 0 <= b[0] < b[2] <= 1920 and 540 <= b[1] < b[3] <= 1080
            and b[2]-b[0] <= 100 and b[3]-b[1] < 90)


def center_identity(identity, count):
    return type(count) is int and (
        (identity == "SINGLE" and count == 1) or (identity == "DISTINCT" and count >= 2))


def center_command(initial, bearing, turned):
    if (not all(number(v) for v in (initial, bearing, turned))
            or not 35 <= abs(initial) <= 65 or not 35 <= abs(bearing) <= 65
            or initial * bearing <= 0 or abs(turned) >= math.radians(abs(initial))):
        return None
    return [0., 0., math.copysign(.20, bearing)]


def checked57(p, auto_search):
    q = p.get("proof57")
    mode = p.get("action57")
    cmd = p.get("cmd")
    if not (
        isinstance(q, dict)
        and mode in ("SCAN", "CENTER", "ALIGN", "VIEWPOINT", "BACKUP", "SIDESTEP", "BYPASS")
        and p.get("valid") is True
        and p.get("why") == mode + "57"
        and p.get("route") == "CHECKED57"
        and all(
            type(p.get(k)) is int and p[k] > 0 and q.get(k) == p[k]
            for k in ("task", "stamp", "seq")
        )
        and q.get("kind") == mode
        and q.get("clear") is True
        and "track" in p
        and q.get("track") == p["track"]
        and all(number(p.get(k)) for k in ("goal", "gap_ms", "reach", "t"))
        and 0 <= p["gap_ms"] <= 50
        and 0.86 <= p["goal"] <= 3.0
        and p.get("close24") is (p["goal"] < 1.5)
        and p.get("sweep17") == "CLEAR"
        and type(cmd) is list
        and len(cmd) == 3
        and all(number(v) for v in cmd)
        and (mode == "SIDESTEP" or cmd[1] == 0)
        and p.get("checked") == q.get("cmd") == cmd
        and q.get("reach") == p["reach"]
        and number(q.get("width"))
        and 0.42 <= q["width"] <= 1
        and number(q.get("heading"))
        and isinstance(q.get("position"), list)
        and len(q["position"]) == 2
        and all(map(number, q["position"]))
        and not any(
            k in p for k in ("trial37", "pivot46", "yaw44", "search43", "corridor38")
        )
    ):
        return False
    lost_reverse = mode == "BACKUP" and q.get("lost_retreat63") is True
    if (("review_retreat_m63" in q or "review_boxes63" in q)
            and not (lost_reverse and q.get("state") == "REVIEW")):
        return False
    if "lost_target63" in q and (not lost_reverse or (q["lost_target63"] is not None
            and (type(q["lost_target63"]) is not int or q["lost_target63"] <= 0))):
        return False
    carry = q.get("continuation63")
    if carry is not None:
        if (mode != "BACKUP" or lost_reverse or not isinstance(carry, dict)
                or not isinstance(q.get("trail58"), dict)
                or q["trail58"].get("locked63") is not True
                or type(carry.get("target")) is not int or carry["target"] <= 0
                or "owner" not in carry or carry["owner"] not in (None, carry["target"])
                or (carry["owner"] is None and not auto_search)
                or p["track"] not in (None, carry["target"])
                or q.get("detectors") not in (0, 1)):
            return False
        if "other64" in carry and not (
                q.get("state") == "LOST" and q["detectors"] == 1
                and carry["owner"] is None and p["track"] is None
                and tiny_other64(carry["other64"], carry["target"])):
            return False
        if q.get("state") == "TRACK":
            if p["track"] != carry["target"] or q.get("identity") not in ("SINGLE", "DISTINCT"):
                return False
        elif q.get("state") not in ("LOST", "CONFIRM", "REBOUND") or q.get("identity") != q["state"]:
            return False
    elif lost_reverse:
        empty = q.get("state") == "LOST" and q.get("detectors") == 0
        weak = (q.get("state") == "LOST" and type(q.get("lost_target63")) is int
                and weak_search_boxes(q.get("weak_boxes63"), q.get("detectors")))
        single = q.get("detectors") == 1 and "review_boxes63" not in q
        review = (q.get("state") == "REVIEW"
                  and type(q.get("lost_target63")) is int and number(q.get("review_retreat_m63"))
                  and q["review_retreat_m63"] > p["goal"] + .10
                  and (single or (isinstance(q.get("trail58"), dict)
                       and q["trail58"].get("locked63") is True
                       and peripheral_boxes63(q.get("review_boxes63"), q["lost_target63"],
                                              q.get("detectors")))))
        if not (auto_search and q.get("identity") == q.get("state")
                and (empty or weak or review) and isinstance(q.get("trail58"), dict)):
            return False
        # A tracking leg keeps its original owner while the same person is
        # under review. A new search leg must always start without a track.
        if p["track"] is not None and not (review and type(p["track"]) is int
                and p["track"] == q["lost_target63"] and q["trail58"].get("locked63") is True):
            return False
    elif mode in ("SCAN", "VIEWPOINT", "BYPASS"):
        if not (
            auto_search
            and p["track"] is None
            and q.get("state")
            in (
                "WAIT",
                "LOST",
                "REVIEW",
                "PARTIAL",
                "NO_MATCH",
                "RESELECT",
                "UNCERTAIN",
            )
        ):
            return False
    elif not (
        type(p["track"]) is int
        and p["track"] > 0
        and q.get("identity") in ("SINGLE", "DISTINCT")
        and q.get("state") == "TRACK"
    ):
        return False
    if mode == "BYPASS":
        return (q["state"] == "LOST" and q.get("detectors") == 0
                and cmd == [BYPASS_SPEED, 0., 0.] and p["reach"] == BYPASS_PROBE
                and type(q.get("leg_seq")) is int and 0 < q["leg_seq"] < p["seq"]
                and number(q.get("remaining")) and 0 < q["remaining"] <= BYPASS_LIMIT
                and q.get("trail58") is None)
    if mode == "CENTER":
        return bool(auto_search and p["reach"] == 0
                    and center_identity(q.get("identity"), q.get("detectors"))
                    and q.get("cause") in ("SPARSE", "LOW_COVERAGE", "TARGET_EDGE")
                    and cmd == center_command(q.get("initial_deg"), q.get("bearing_deg"),
                                              q.get("turned_rad")))
    if mode == "SCAN":
        speeds = (0.14, 0.18, 0.20, 0.22, LOST_SCAN_W) if q["state"] == "LOST" else (0.18, 0.20, 0.22)
        return cmd[0] == p["reach"] == 0 and abs(cmd[2]) in speeds
    if mode == "ALIGN":
        a = p.get("align57")
        return bool(
            isinstance(a, dict)
            and type(a.get("ref")) is int
            and 0 < a["ref"] < p["seq"]
            and number(a.get("age"))
            and 0 < a["age"] <= 0.24
            and number(a.get("front"))
            and a["front"] > p["goal"] + 0.1
            and cmd[0] == p["reach"] == 0
            and abs(cmd[2]) == 0.07
        )
    strip = q.get("strip")
    trail = q.get("trail58")
    if mode == "SIDESTEP":
        return bool(
            trail is None and isinstance(strip, dict)
            and strip.get("sign") in (-1, 1)
            and cmd == [0.0, strip["sign"] * SIDE_SPEED, 0.0]
            and strip.get("clear") is True and strip.get("raw_ok58") is True
            and strip.get("stamp58") == p["stamp"] and strip.get("covered") == 51
            and type(strip.get("epoch")) is int and strip["epoch"] > 0
            and type(strip.get("points")) is int and strip["points"] > 0
            and number(strip.get("max_gap")) and 0 <= strip["max_gap"] <= 0.075
            and type(q.get("leg_seq")) is int and 0 < q["leg_seq"] < p["seq"]
            and number(p.get("distance")) and p["distance"] > p["goal"] + 0.10
            and p["reach"] == SIDE_PROBE
        )
    if trail is not None:
        if (
            mode != "BACKUP"
            or not isinstance(trail, dict)
            or not isinstance(strip, dict)
            or trail.get("source") != "ONLINE_MAP"
            or trail.get("reason") != "SUPPORTED"
            or any(trail.get(k) != p[k] for k in ("task", "seq", "stamp"))
            or type(trail.get("epoch")) is not int
            or trail["epoch"] < 1
            or not tail_coverage58(trail)
            or trail.get("coverage_seq63") != q.get("leg_seq")
            or trail.get("locked63") is not (q.get("leg_seq") != p["seq"])
            or trail.get("raw_ok") is not True
            or strip.get("raw_ok58") is not True
            or strip.get("stamp58") != p["stamp"]
            or type(strip.get("points")) is not int
            or strip["points"] < 0
            or type(strip.get("clear")) is not bool
            or not number(q.get("remaining"))
            or not max(0.04, min(0.22, q["remaining"] + 0.02)) - 1e-7
            <= trail["required_m"]
            <= REVERSE_PROBE
        ):
            return False
    elif not (
        isinstance(strip, dict)
        and strip.get("clear") is True
        and type(strip.get("points")) is int
        and strip["points"] > 0
        and number(strip.get("max_gap"))
        and 0 <= strip["max_gap"] <= 0.075
    ):
        return False
    if mode == "VIEWPOINT":
        return (
            q.get("detectors") == 0 and cmd == [0.05, 0.0, 0.0] and p["reach"] == 0.24
        )
    return (
        type(q.get("leg_seq")) is int
        and 0 < q["leg_seq"] <= p["seq"]
        and number(q.get("remaining"))
        and 0 < q["remaining"] <= REVERSE_DISTANCE
        and (abs(p["reach"] - reverse_reach(q["remaining"], trail["required_m"])) <= 1e-7
             if trail is not None else p["reach"] == .22 and q["leg_seq"] < p["seq"])
        and cmd == [reverse_vx(q["remaining"], p["reach"]), 0.0, 0.0]
        and (lost_reverse or carry is not None or (number(p.get("distance"))
                              and p["distance"] > p["goal"] + 0.055))
    )


def current_pose_matches(feedback, proof):
    xy = feedback.get("position", [])[:2]
    return (
        len(xy) == 2 and all(number(v) for v in xy)
        and number(feedback.get("heading"))
        and math.dist(xy, proof["position"]) <= 0.08
        and abs(math.remainder(feedback["heading"] - proof["heading"], math.tau)) <= 0.13
    )
