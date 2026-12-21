"""Optional offline comparison with the *original* send timestamps and odometry.
Does not enter the live decision path. It cannot predict DDS, gait or stopping."""

import json
from collections import deque
from proof57 import current_pose_matches
from limits6 import check_state, FRAME_MAX, number


class Odometry:
    def __init__(self, z):
        self.states = None
        if not {"sport_state.jsonl", "cloud.jsonl"} <= set(z.namelist()):
            return
        with z.open("cloud.jsonl") as f:
            self.tc = {q["seq"]: q["t"] for q in map(json.loads, f)}
        self.file = z.open("sport_state.jsonl")
        self.states = map(json.loads, self.file)
        self.cur = next(self.states, None)
        self.last = None

    def close(self):
        if self.states is not None:
            self.file.close()

    def check(self, r, plan):
        if not plan.get("valid") or plan.get("action57") != "BACKUP":
            return None
        q = plan["proof57"]
        if not q.get("trail58"):
            return "DIRECT"
        t = (r.get("timing21") or {}).get("to_send_ms59")
        if self.states is None or t is None or r["seq"] not in self.tc:
            return "NO_TIMING"
        if not 0 <= t <= FRAME_MAX * 1000:
            return "LATE"
        at = self.tc[r["seq"]] + t * 0.001
        while self.cur is not None and self.cur["t"] <= at:
            self.last = self.cur
            self.cur = next(self.states, None)
        if self.last is None or check_state(self.last, at) != "OK":
            return "NO_STATE"
        return "PASS" if current_pose_matches(self.last, q) else "POSE_DISAGREEMENT"


def record58(history, f):
    import math

    pos = f.get("position", [])
    if len(pos) < 2 or not all(
        number(v) for v in [*pos[:2], f.get("heading"), f.get("t")]
    ):
        history.clear()
        return
    t = f["t"]
    if history:
        a, x, y, yaw = history[-1]
        if (
            not 0 < t - a <= 0.16
            or math.hypot(pos[0] - x, pos[1] - y) > 0.60 * (t - a) + 0.055
            or abs(math.remainder(yaw - f["heading"], math.tau)) > 0.07
        ):
            history.clear()
    history.append((t, pos[0], pos[1], f["heading"]))


def feedback_intervals(events, states):
    """Compare negative Move acknowledgements to projected odometry.
    Split on stop, handoff and retry. Missing/discontinuous samples give a null distance."""
    import math

    spans = []
    current = None
    for e in events:
        tag = e.get("event")
        if tag not in ("MOVE", "STOP", "FAULT", "DISARM"):
            continue
        t = e.get("t")
        if t is None:
            continue
        reverse = tag == "MOVE" and e.get("code") == 0 and e.get("cmd", [0])[0] < 0
        if current is not None and (
            not reverse
            or t - current["last"] > FRAME_MAX
            or current["session"] != e.get("session")
        ):
            current["until"] = min(t, current["last"] + 0.16)
            current = None
        if not reverse:
            continue
        if current is None:
            current = dict(
                session=e.get("session"), start=t, first_seq=e.get("seq"), acks=0
            )
            spans.append(current)
        current.update(last=t, last_seq=e.get("seq"), acks=current["acks"] + 1)
    if not spans:
        return []
    s = list(states)
    index = 0
    for seg in spans:
        seg["net_back_m"] = None
        while index + 1 < len(s) and s[index + 1]["t"] <= seg["start"]:
            index += 1
        end = seg.get("until", seg["last"])
        j = index
        while j < len(s) and s[j]["t"] <= end:
            j += 1
        group = s[index:j]
        if (
            len(group) < 2
            or not 0 <= seg["start"] - group[0]["t"] <= 0.10
            or end - group[-1]["t"] > 0.10
        ):
            continue
        hist = deque()
        for f in group:
            record58(hist, f)
        if len(hist) != len(group):
            continue
        _, x, y, a = hist[0]
        _, u, v, _ = hist[-1]
        seg["net_back_m"] = round((x - u) * math.cos(a) + (y - v) * math.sin(a), 4)
    return spans
