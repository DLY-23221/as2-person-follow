"""Dedicated AS2 SDK process. Motion requires a fresh local target, explicit task intent and continuous feedback."""

from __future__ import annotations
import json, math, select, time
from collections import deque
from limits6 import (
    MOVING_W,
    FB_MAX,
    FRAME_MAX,
    MAX_V,
    MAX_W,
    MAX_Y,
    check_state,
    number,
    quiet,
)
from limits6 import (
    MAX_SPEED_XY,
    BRAKE_SPEEDS,
    CLOSE_MIN,
    CLOSE_SPEED,
    horizon46,
)
from tune63 import NEAR_V_MPS, NEAR_W_RAD_S, DRIVE_W_RAD_S, PIVOT_W_RAD_S
from tune63 import SIDE_DISTANCE, FORWARD_PROFILES, forward_cap, BYPASS_LIMIT, detour_cap
from tune63 import MOVE_INTERVAL_S, YAW_ACCEL, WIDE_DETOUR_YAW_ACCEL
from tune63 import REVERSE_DISTANCE
from service54 import Service
from wire43 import emit

ZERO = (0.0, 0.0, 0.0)
# Keep the operator's selection through one late pair, never an old velocity.
# The movement deadline remains FRAME_MAX, and a measurement gap > FRAME_MAX disarms.
PAIR_RECHECK = 0.34
START_WINDOW = 0.60
# Time for a short interruption, StopMove verification and 3 fresh frames.
RESUME_WINDOW = 0.90
# The SDK timeout is 80 ms. Space further StopMove calls across a short
# outage, leaving time between calls to process feedback and cancellation.
STOP_RETRY_INTERVAL = .12
STOP_ACK_WINDOW = 2.
RPC_WAITS = {"MOVE_RPC_TIMEOUT", "SERVICE_RPC_TIMEOUT", "STOP_RPC_TIMEOUT"}
TRANSIENT = {"PROCESS_STALE", "UNKNOWN_GROUND"}
# Task intent may outlive a visual interruption. A new session still needs
# a verified current target, fresh data, a clear trajectory and low gear.
VISUAL_WAIT = {
    "BACKUP_NOT_ACTIVE",
    "REVIEW",
    "IDENTITY_REVIEW",
    "PARTIAL",
    "LOST",
    "CONFIRM",
    "REBOUND",
    "REID_AMBIGUOUS",
    "TARGET_OVERLAP",
    "REID_RECHECK",
    "IDENTITY_INTERRUPTED",
    "TARGET_EDGE",
    "WEAK_TARGET",
    "TARGET_UNCERTAIN",
    "NO_REID_DATA",
    "NO_MASK_OR_SCAN",
    "RANGE_MISMATCH",
    "RANGE_JUMP",
    "SMALL",
    "BODY_CROP",
    "EDGE_CROP",
    "TWO_LAYERS",
    "MIXED_DEPTH",
    "WIDE_DEPTH",
    "POSSIBLE_WALL",
}
PAUSES = {
    "AUTO_RECHECK",
    "TRAJECTORY_BLOCKED",
    "PATH_BLOCKED",
    "FLOOR_UNKNOWN",
    "BODY_BLOCKED",
    "PERSON_CLOSE",
    "RANGE_UNCERTAIN",
    "NO_FLOOR",
    "SPARSE",
    "LOW_COVERAGE",
    "LOW_SHARED_SUPPORT",
    "PROJECTION_DISAGREEMENT",
}

# Depth-quality holds must zero velocity without a hard StopMove or a disarm.
SOFT_DEPTH_HOLD = {"WIDE_DEPTH", "TWO_LAYERS", "RANGE_MISMATCH"}


# Revoke the current velocity session, retaining only the original follow task.
# The same guard and service preflight as a fresh start are required.
RECOVER45 = {
    "SELF_REF_UNCERTAIN",
    "UNKNOWN_GROUND",
    "START_TIMEOUT",
    "START_INTERRUPTED",
    "RECOVERY_TIMEOUT",
    "SERVICE_STALE",
    "TARGET_CHANGED",
}

def key(p):
    if p.get("action57") == "BACKUP" and isinstance(p.get("proof57"), dict):
        carry = p["proof57"].get("continuation63")
        if isinstance(carry, dict):
            return p.get("task"), carry.get("owner")
    return p.get("task"), p.get("track")


def verified(p, brake_test=None, auto_search=False, max_forward=MAX_V):
    if brake_test is not None or max_forward not in FORWARD_PROFILES or "yaw44" in p or "pivot46" in p:
        return False
    if "action57" in p:
        from proof57 import checked57

        return checked57(p, auto_search)
    if "search43" in p:
        from seek43 import valid_turn

        return bool(auto_search and valid_turn(p) and proof56(p, "SEARCH"))
    if p.get("why") == "IDENTITY_SCAN":
        cmd = p.get("cmd")
        return bool(
            auto_search
            and p.get("valid") is True
            and p.get("route") == "IDENTITY_SCAN"
            and p.get("reach") == 0
            and p.get("sweep17") == "CLEAR"
            and p.get("checked") == list(cmd)
            and all(
                type(p.get(k)) is int and p[k] > 0
                for k in ("task", "track", "seq", "stamp")
            )
            and 0 <= p.get("gap_ms", 999) <= 50
            and type(cmd) in (list, tuple)
            and len(cmd) == 3
            and all(number(v) for v in cmd)
            and cmd[0] == 0.0
            and cmd[1] == 0.0
            and 0 < abs(cmd[2]) <= NEAR_W_RAD_S
        )
    limit = max_forward if brake_test is None else brake_test
    if p.get("trial37") != brake_test:
        return False
    if (
        p.get("valid") is not True
        or not all(
            type(p.get(k)) is int and p[k] > 0
            for k in ("task", "track", "seq", "stamp")
        )
        or not all(
            number(p.get(k))
            for k in ("t", "goal", "distance", "error_px", "gap_ms", "reach")
        )
        or not CLOSE_MIN <= p["goal"] <= 3.0
        or (p["goal"] < 1.5) != (p.get("close24") is True)
        or not (CLOSE_MIN if p["goal"] < 1.5 else 1.23) <= p["distance"] <= 6
        or abs(p["error_px"]) > 960
        or not 0 <= p["gap_ms"] <= 50
    ):
        return False
    cmd = p.get("cmd")
    if (
        type(cmd) not in (list, tuple)
        or len(cmd) != 3
        or not all(number(v) for v in cmd)
    ):
        return False
    if p.get("checked") != list(cmd) or p.get("sweep17") != (
        "CLEAR" if any(cmd) else "HOLD"
    ):
        return False
    x, y, w = cmd
    if brake_test and (
        w != 0 or y != 0 or x <= 0 or p["distance"] < 2.5 or p["why"] != "APPROACH"
    ):
        return False
    if p["goal"] < 1.5 and p["distance"] < 1.5 and (x > NEAR_V_MPS or abs(w) > NEAR_W_RAD_S):
        return False
    if not (
        0 <= x <= limit
        and abs(y) <= MAX_Y
        and math.hypot(x, y) <= limit + 0.000002
        and abs(w) <= PIVOT_W_RAD_S
    ):
        return False
    if x and abs(w) > DRIVE_W_RAD_S:
        return False
    if (x or w) and p["goal"] < 1.5 and p["distance"] <= p["goal"] + 0.055:
        return False
    if not (x or y or w):
        return (
            p["why"] == "AT_DISTANCE"
            and p["route"] == "ROTATE_CLEAR"
            and p["distance"] <= p["goal"] + 0.10
            and p.get("corridor38") is None
        )
    if (
        not p.get("close24")
        or y != 0
        or p.get("route") != "LATTICE56"
        or p["distance"] <= p["goal"] + 0.055
    ):
        return False
    if x > 0:
        if not (
            p["why"] == "NAV_DRIVE"
            and p["reach"] >= horizon46(x, p["goal"], p["distance"])
            and x <= forward_cap(p["goal"], p["distance"])
            and (x <= MAX_V or abs(w) <= 0.20)
            and proof56(p, "DRIVE", max_forward)
        ):
            return False
        proof = p["corridor38"]
        if proof.get("off_axis") is True:
            return (
                x <= NEAR_V_MPS
                and number(proof.get("agreement"))
                and 0 <= proof["agreement"] <= 0.15
                and p.get("distance_request26") == "FOLLOW"
            )
        return (
            proof.get("off_axis") is False
            and number(proof.get("agreement"))
            and 0 <= proof["agreement"] <= 0.15
            and p.get("distance_request26") == "FOLLOW"
        )
    return (
        p["why"] == "NAV_PIVOT" and w != 0 and p["reach"] == 0 and proof56(p, "PIVOT")
    )


def proof56(p, mode, max_forward=MAX_V):
    a = p.get("corridor38")
    if not isinstance(a, dict) or a.get("kind") != "NAV56" or a.get("mode") != mode:
        return False
    v = a.get("proposal")
    k = a.get("scale")
    return bool(
        all(
            type(a.get(f)) is int and a[f] == p[f]
            for f in ("seq", "stamp", "task", "track")
        )
        and (
            a.get("identity") == "LOST"
            if mode == "SEARCH"
            else a.get("identity") in ("SINGLE", "DISTINCT")
        )
        and number(a.get("width_m"))
        and number(a.get("route_width_m"))
        and 0.42 <= a["width_m"] <= a["route_width_m"] <= 1.0
        and (p["cmd"][0] <= MAX_V or a.get("detour63") is False
             or (a.get("detour63") is True and p["cmd"][0] <= detour_cap(a["width_m"])))
        and a.get("cmd") == p["cmd"]
        and a.get("probe_m") == p["reach"]
        and number(k)
        and 0 < k <= 1
        and isinstance(v, list)
        and len(v) == 3
        and all(number(q) for q in v)
        and 0 <= v[0] <= max_forward
        and v[1] == 0
        and (v[0] > 0) == (mode == "DRIVE")
        and abs(v[2]) <= (DRIVE_W_RAD_S if v[0] else PIVOT_W_RAD_S)
        and [round(q * k, 6) for q in v] == p["cmd"]
    )


def continuation_only(proof):
    return proof.get("continuation63") is not None or "review_boxes63" in proof


def reverse_binding(p):
    proof = p["proof57"]
    carry = proof.get("continuation63")
    target = carry["target"] if carry else proof.get("lost_target63", p["track"])
    return key(p), proof["leg_seq"], proof["trail58"]["epoch"], target


class ReverseProgress:
    """Integrate acknowledged, acceleration-limited commands between odometry fixes."""
    def __init__(self, task, xy, heading):
        self.task = task
        self.xy, self.heading = tuple(xy), heading
        self.last_t = None
        self.starts = 0
        self.commanded_s = self.commanded_m = self.ramp_s = self.continuous_s = 0.
        self.back_m = 0.
        self.start_m = 0.
        self.recent = deque()
        self.grace_until = None

    def accrue(self, now):
        if self.last_t is None:
            return
        dt = max(0., now - self.last_t)
        self.last_t = now
        self.commanded_s += dt
        self.continuous_s += dt
        self.commanded_m += dt * -self.vx
        if self.ramping:
            self.ramp_s += dt

    def sent(self, now, vx, requested):
        self.accrue(now)
        if self.last_t is None:
            self.starts += 1
            self.continuous_s = 0.
            self.start_m = self.back_m
            self.recent.clear()
            self.recent.append((now, self.back_m))
        self.last_t, self.vx = now, vx
        self.ramping = vx > requested + 1e-6

    def pause(self, now):
        self.accrue(now)
        self.last_t = None

    def check(self, now, xy):
        self.accrue(now)
        self.back_m = ((self.xy[0] - xy[0]) * math.cos(self.heading)
                       + (self.xy[1] - xy[1]) * math.sin(self.heading))
        if self.back_m < -.035:
            return "WRONG_DIRECTION"
        if self.last_t is not None:
            self.recent.append((now, self.back_m))
            while self.recent and now - self.recent[0][0] > .20:
                self.recent.popleft()
        if self.back_m < .01:
            if self.continuous_s > 1.5:
                return "CONTINUOUS_NO_PROGRESS"
            if self.starts > 1:
                if self.commanded_s >= 5.:
                    return "RESTART_NO_PROGRESS"
                if self.commanded_m >= REVERSE_DISTANCE:
                    # A restart can be recovering a small forward lean. Give
                    # measured progress a single short window to reach net 1 cm.
                    advancing = (self.last_t is not None and self.back_m - self.start_m >= .01
                                 and self.back_m - self.recent[0][1] >= .005)
                    if not advancing:
                        return "RESTART_NO_PROGRESS"
                    if self.grace_until is None:
                        self.grace_until = now + .30
                    if now >= self.grace_until:
                        return "RESTART_NO_PROGRESS"

    def stats(self):
        return dict(starts=self.starts, continuous_s=round(self.continuous_s, 3),
                    burst_m=round(self.back_m - self.start_m, 4),
                    progress_grace=self.grace_until is not None,
                    commanded_s=round(self.commanded_s, 3), ramp_s=round(self.ramp_s, 3),
                    commanded_m=round(self.commanded_m, 4), back_m=round(self.back_m, 4))


class Guard:
    def __init__(
        self,
        client,
        log,
        clock=time.monotonic,
        short_goal=None,
        auto_follow=False,
        brake_test=None,
        auto_search=False,
        auto_low=False,
        max_forward=MAX_V,
        allow_reverse=False,
        rear_trail=False,
        search_step=False,
        allow_sidestep=False,
    ):

        self.reverse57 = allow_reverse and auto_follow
        self.side63 = bool(allow_sidestep and auto_follow and not brake_test)
        self.failed_side = None
        self.retrace58 = bool(self.reverse57 and rear_trail)
        self.step57 = search_step and auto_search and auto_follow
        self.walk57 = None
        self.reverse_time = 0.0
        self.failed_reverse = None
        self.reverse_watch = None
        self.reverse_fault_task = None
        self.reverse_retry = None
        self.retried_task = None
        self.started_reverse63 = None
        self.view57 = None
        if brake_test is not None and brake_test not in BRAKE_SPEEDS:
            raise ValueError("invalid brake speed")
        if max_forward not in FORWARD_PROFILES or brake_test is not None:
            raise ValueError("invalid speed profile")
        self.max_forward = max_forward
        self.brake_test = brake_test
        self.trial_outcome = None
        self.trial_start = self.plateau = None
        self.auto_enabled = bool(auto_follow and client is not None)
        self.yaw_ref44 = None
        self.auto_low44 = bool(self.auto_enabled and auto_low and brake_test is None)
        self.scan_enabled = bool(
            auto_search and self.auto_enabled and brake_test is None
        )
        self.scan_ref = None
        self.auto_task = 1 if self.auto_enabled else None
        self.wait34 = None
        self.operator_task = 1
        self.off45 = None
        self.wait_reason45 = None
        self.id_phase26 = None
        self.post_stop25 = False
        self.extra_settle = False
        self.short_goal = short_goal
        self.client = client
        self.log = log
        self.clock = clock
        self.feedback = self.frame = self.fault = self.pending = self.verify = (
            self.still
        ) = None
        self.active = self.need_stop = False
        self.stop_retry_at = None
        self.settling_for64 = None
        self.stop_ack_deadline = None
        self.session = None
        self.start_deadline = -1.0
        self.moves = self.stops = self.translations = self.hits = self.serial = 0
        self.overlap_zero = None
        self.last = ZERO
        self.sent = -10.0
        self.notice = ""
        self.until = -1.0
        self.service = None
        self.resume_by = self.resume_after = None
        self.yaw_check = None

    def accepts(self, p):
        if not verified(p, self.brake_test, self.scan_enabled, self.max_forward):
            return False
        if p.get("action57"):
            a = p["action57"]
            if a == "ALIGN":
                h = p["align57"]
                return bool(
                    self.active
                    and self.session == key(p)
                    and self.yaw_ref44
                    and self.yaw_ref44[:3] == (key(p), h["ref"], p["goal"])
                    and abs(p["t"] - self.yaw_ref44[3] - h["age"]) < 0.001
                )
            if p.get("task") != self.auto_task:
                return False
            if a == "SIDESTEP":
                return self.side63 and self.failed_side != (p["task"], a, p["proof57"]["leg_seq"])
            if a == "BACKUP":
                proof = p["proof57"]
                has_map = proof.get("trail58") is not None
                if continuation_only(proof):
                    leg = reverse_binding(p)
                    if not (self.active and self.session == key(p) and self.need_stop
                            and self.last[0] < 0 and leg == self.started_reverse63):
                        return False
                if (key(p)[1] is None or proof.get("lost_retreat63")) and not self.step57:
                    return False
                return self.reverse57 and has_map == self.retrace58
            return bool(self.scan_enabled and (a not in ("VIEWPOINT", "BYPASS") or self.step57))
        if "search43" not in p:
            return True
        from seek43 import LIFETIME

        if not self.scan_ref or self.auto_task != p["task"]:
            return False
        k, seq, t, goal, style = self.scan_ref
        age = p["t"] - t
        q = p["search43"]
        return (
            key(p) == k
            and q["ref"] == seq
            and p["goal"] == goal
            and q["style"] == style
            and abs(age - q["age"]) < 0.001
            and self.clock() - t < LIFETIME
        )

    def event(self, name, **data):
        self.log(
            dict(
                t=self.clock(),
                event=name,
                session=self.serial,
                seq=self.frame.get("seq") if self.frame else None,
                **data,
            )
        )
        if name in ("STOP", "REJECT", "DISARM", "FAULT", "LOW_CONFIRMED", "START"):
            self.notice = (
                "AUTO WAIT / FRESH DATA"
                if name == "DISARM" and self.wait34
                else name + " " + str(data.get("why", ""))
            )
            self.until = self.clock() + 1.6

    def state(self, f):
        if self.feedback and not 0 < f["t"] - self.feedback["t"] <= FB_MAX:
            self.still = None
            if f["t"] <= self.feedback["t"]:
                self.stop("BAD_STATE", fatal=True)
                return
            if self.active:
                self.stop("STATE_GAP", release=True)
            if self.wait34:
                self.hits = 0
                self.wait34 = (self.wait34[0], self.clock())
        self.feedback = f
        now = self.clock()
        reason = check_state(f, now)
        if (
            self.auto_task is not None
            and not self.active
            and reason in ("ATTITUDE", "FEEDBACK_LIMIT", "STATE_ERROR", "BAD_STATE")
        ):
            self.cancel_task45(reason)
        if self.active and self.verify is not None:
            if reason == "FEEDBACK_LIMIT":
                self.stop(reason)
            elif (
                self.post_stop25
                and reason == "OK"
                and not self.extra_settle
                and 0 <= f["t"] - self.verify <= 0.12
                and abs(f["vz"]) > 0.45
            ):
                # This is a settling-time hint only, never a veto or a waiver.
                # Keep the longer quiet verification after a pronounced post-stop bounce.
                self.extra_settle = True
                self.event("STOP_SETTLE", vz=f["vz"])
        if reason == "OK" and quiet(f):
            if self.still is None and (self.verify is None or f["t"] >= self.verify):
                self.still = f["t"]
        else:
            self.still = None

    def cancel_task45(self, why):
        self.reverse_retry = None
        previous = self.auto_task
        self.auto_task = self.scan_ref = self.wait34 = self.wait_reason45 = None
        if previous is not None:
            self.off45 = why
            self.event("AUTO_CANCEL", why=why, task=previous)

    def reverse_elapsed(self, now):
        moving = self.need_stop and self.last[0] < 0
        return self.reverse_time + (max(0.0, now - self.sent) if moving else 0.0)

    def pause_reverse(self):
        self.started_reverse63 = None
        now = self.clock()
        self.reverse_time = self.reverse_elapsed(now)
        if self.reverse_watch and self.reverse_watch.last_t is not None:
            self.reverse_watch.pause(now)
            return self.reverse_watch.stats()

    def request_stop(self):
        self.stops += 1
        try:
            code = self.client.StopMove()
        except Exception:
            return None
        return code if type(code) is int else None

    def release_session(self):
        self.yaw_ref44 = None
        self.id_phase26 = None
        self.post_stop25 = self.extra_settle = False
        self.resume_by = self.resume_after = None
        self.active = False
        self.pending = self.session = None

    def retry_stop(self, now):
        if now < self.stop_ack_deadline:
            if now < self.stop_retry_at:
                return
            code = self.request_stop()
            end = self.clock()
            self.event("STOP_RETRY", acknowledged=code == 0, code=code,
                       rpc_ms=round(1000 * (end - now), 3))
            if code == 3104 and end < self.stop_ack_deadline:
                self.stop_retry_at = end + STOP_RETRY_INTERVAL
                return
            if code == 0 and end <= self.stop_ack_deadline:
                self.stop_retry_at = self.stop_ack_deadline = None
                # Feedback from before the ACK cannot prove a completed stop.
                self.verify = end
                self.still = None
                self.hits = 0
                if self.wait34:
                    self.wait34 = self.wait34[0], end
                return
        self.stop_retry_at = self.stop_ack_deadline = None
        self.verify = None
        if not self.fault:
            self.stop("STOP_NOT_ACKNOWLEDGED", fatal=True)

    def stop(self, why, release=True, fatal=False, *, plan_pause=False):
        self.overlap_zero = None
        was = self.active
        session = self.session
        reverse = self.pause_reverse()
        if self.brake_test and self.need_stop:
            self.trial_outcome = why
            # One pulse per explicit task, even after an interrupted trial.
            release = True
            self.cancel_task45(why)
            self.trial_start = self.plateau = None
        # Preserve only the task, never the old motion session or velocity.
        # Wait only binds the original task/track and a minimum capture time.
        # No movement without a new stop acknowledgement (when moving), a
        # verified standstill, fresh plans, state samples and a service RPC.
        timeout = why in (
            "MOVE_RPC_TIMEOUT",
            "SERVICE_RPC_TIMEOUT",
            "FRAME_STALE",
            "FRAME_GAP",
            "PROCESS_STALE",
            "STATE_GAP",
            "STATE_STALE",
        )
        if (
            release
            and (timeout or why in RECOVER45 or plan_pause)
            and not fatal
            and self.auto_task is not None
            and self.auto_enabled
            and not self.brake_test
            and not self.fault
            and (self.wait34 or (self.session and self.session[0] == self.auto_task))
            and (not self.frame or self.clock() >= self.frame["t"])
        ):
            if why == "TARGET_CHANGED":
                self.scan_ref = None
            if self.wait34 is None:
                self.wait34 = (self.session, self.clock())
                self.wait_reason45 = why
                self.event("WAIT_FRESH", why=why, track=self.session[1])
        elif (
            release
            and why == "FRAME_STALE"
            and self.auto_enabled
            and not self.brake_test
            and not self.fault
            and not fatal
            and self.auto_task is not None
            and not was
            and self.session is None
            and not self.need_stop
            and self.pending is None
            and self.wait34 is None
            and self.frame
            and self.frame.get("task") == self.auto_task
            and self.clock() - self.frame["t"] > FRAME_MAX
        ):
            # R6.45 seq 1280: the previous LOST already released the motion session.
            # Drop the late frame, not the operator's intent. The common cleanup
            # below resets hits, all commands and any pending start. Never invent
            # a track ID from a packet without a target.
            self.event(
                "IDLE_FRAME_EXPIRED",
                task=self.auto_task,
                age_ms=round(1000 * (self.clock() - self.frame["t"]), 2),
            )
        elif (
            fatal
            or why == "OPERATOR"
            or (release and why not in VISUAL_WAIT and why not in PAUSES)
        ):
            self.cancel_task45(why)
        if self.auto_task is None:
            self.scan_ref = None
            self.wait34 = None
        if release or fatal:
            self.release_session()
        moving = self.need_stop
        self.need_stop = False
        self.hits = 0
        self.last = ZERO
        self.yaw_check = None
        if moving:
            self.settling_for64 = why
            request_t = self.clock()
            timeouts_only = True
            for attempt in range(1, 4):
                code = self.request_stop()
                timeouts_only = timeouts_only and code == 3104
                if code == 0:
                    break
            ok = code == 0
            self.verify = self.clock()
            if ok and self.wait34:
                self.wait34 = (self.wait34[0], self.verify)
            self.post_stop25 = bool(
                ok
                and self.active
                and not release
                and not fatal
                and why in {"TRAJECTORY_BLOCKED", "UNKNOWN_GROUND"}
            )
            self.extra_settle = False
            self.still = None
            self.event(
                "STOP",
                why=why,
                **({"reverse63": reverse} if reverse else {}),
                collision33=self.frame.get("collision33")
                if self.frame and why == "TRAJECTORY_BLOCKED"
                else None,
                acknowledged=ok,
                attempts=attempt,
                code=code if type(code) is int else None,
                request_t=request_t,
                age_ms59=round(1000 * (request_t - self.frame["t"]), 3)
                if self.frame
                else None,
                since_view_ms59=round(1000 * (request_t - self.received59), 3)
                if hasattr(self, "received59")
                else None,
                rpc_ms=round((self.clock() - request_t) * 1000, 3),
            )
            if (timeouts_only and self.auto_enabled and not self.brake_test
                    and not fatal and not self.fault and session):
                self.release_session()
                self.stop_retry_at = self.verify + STOP_RETRY_INTERVAL
                self.stop_ack_deadline = request_t + STOP_ACK_WINDOW
                if self.auto_task is not None and self.auto_task == session[0]:
                    if not self.wait34:
                        self.event("WAIT_FRESH", why="STOP_RPC_TIMEOUT", track=session[1])
                    self.wait34 = session, self.verify
                    self.wait_reason45 = "STOP_RPC_TIMEOUT"
                self.event("STOP_ACK_WAIT", task=self.auto_task, why=why)
            elif not ok:
                fatal = True
                why = "STOP_NOT_ACKNOWLEDGED"
                self.active = False
                self.session = None
        if was and not self.active:
            self.event(
                "DISARM", why=why, retained_task=self.auto_task if not fatal else None
            )
        if fatal:
            self.cancel_task45(why)
            self.fault = why
            self.event("FAULT", why=why)

    def soft_hold(self, why, *, overlap=False):
        # Depth-quality gates hold the robot without a hard StopMove or a
        # session disarm. A zero-velocity Move decelerates smoothly, and the
        # reset hit count still requires three fresh verified frames before
        # forward motion resumes.
        self.pause_reverse()
        self.hits = 0
        self.last = ZERO
        self.yaw_check = None
        self.resume_by = self.resume_after = None
        if self.need_stop:
            self.sent = self.clock()
            try:
                code = self.client.Move(0.0, 0.0, 0.0)
            except Exception:
                code = None
            self.event("SOFT_HOLD", why=why, code=code if type(code) is int else None)
            if type(code) is not int or code != 0:
                self.stop("HOLD_NOT_ACKNOWLEDGED", plan_pause=True)
                return
            if overlap:
                # Keep StopMove armed until fresh feedback confirms the zero.
                self.overlap_zero = self.clock()
                return
        self.need_stop = False

    def reverse_replan(self):
        """Only a confirmed standstill may request a new mapped route."""
        retry = self.reverse_retry
        if (retry and "after" in retry and self.auto_task == retry["task"]
                and self.verify is None and not self.fault and not self.need_stop
                and self.still is not None and check_state(self.feedback, self.clock()) == "OK"):
            return retry.copy()

    def retry_packet(self, p):
        retry = self.reverse_replan()
        q = p["proof57"]
        trail = q.get("trail58")
        # verified() already binds coverage_seq63, scan, pose and current
        # clearance to this leg. A renumbered old plan alone cannot restart.
        return (retry and trail and not continuation_only(q)
                and key(p) == (retry["task"], retry["owner"])
                and trail["epoch"] == retry["epoch"]
                and q.get("retry_of63") == retry["leg"]
                and q["leg_seq"] > retry["after"]
                and q["remaining"] <= retry["remaining"] + 1e-7
                and 0 <= self.clock() - p["t"] <= FRAME_MAX)

    def new_task(self, task):
        # Separate, explicit new description / R after a cancellation.
        if (
            self.auto_enabled
            and not self.active
            and not self.fault
            and type(task) is int
            and task > self.operator_task
        ):
            self.trial_outcome = None
            self.reverse_retry = None
            self.wait34 = None
            self.scan_ref = None
            self.operator_task = task
            self.off45 = self.wait_reason45 = None
            self.auto_task = task
            self.hits = 0
            self.event("AUTO_TASK", task=task)

    def auto_start(self, measure, finished):
        p = self.frame
        if (
            self.auto_low44
            and self.auto_task
            and p
            and p.get("task") == self.auto_task
            and self.service
            and not self.active
            and self.serial == 0
        ):
            if self.service.state.get("ready") or self.service.meta.get("low_requests"):
                self.auto_low44 = False
            elif (
                self.service.can_low()
                and "search43" not in p
                and "yaw44" not in p
                and self.accepts(p)
                and not finished()
            ):
                self.auto_low44 = False
                self.service.select_low(
                    dict(seq=p["seq"], t=p["t"]), measure, finished, automatic=True
                )
                return
        if (
            not self.auto_enabled
            or self.auto_task is None
            or self.active
            or not p
            or p.get("task") != self.auto_task
            or not self.can_start()
            or self.reason() != "READY"
        ):
            return
        self.start(
            dict(task=p["task"], track=p["track"], seq=p["seq"], t=p["t"]),
            measure,
            finished,
            automatic=True,
        )

    @property
    def rechecking(self):
        return self.resume_by is not None or self.resume_after is not None

    def expire_recheck(self):
        # Consume this deadline once. Both view() and tick() can reach it.
        if (
            self.auto_task is not None
            and self.session
            and self.session[0] == self.auto_task
            and not self.fault
            and not self.need_stop
        ):
            self.resume_by = None
            self.resume_after = self.clock()
            self.stop("AUTO_RECHECK", release=False)
            self.event("RECHECK_EXPIRED", track=self.session[1])
        else:
            self.stop("RECOVERY_TIMEOUT")

    def can_handoff(self, previous, p):
        """Only a verified transition between tracking and search in the same task."""
        if not previous or previous[0] != self.auto_task or p.get("task") != self.auto_task:
            return False
        track = key(p)[1]
        if previous[1] is None:
            return type(track) is int and track > 0 and self.accepts(p)
        if track is not None or not self.accepts(p):
            return False
        action = p.get("action57")
        return (action in ("SCAN", "VIEWPOINT", "BYPASS")
                or (action == "BACKUP" and p["proof57"].get("lost_retreat63") is True))

    def view(self, p):
        # Bind proximity permission to process launch, independent of plan packets.
        if p.get("valid") and (
            (self.short_goal is None and p.get("close24") is True)
            or (self.short_goal is not None and p.get("goal") != self.short_goal)
        ):
            self.frame = None
            self.stop("GOAL_MISMATCH", fatal=True)
            return
        old = self.frame
        now = self.clock()
        self.received59 = now
        if (
            not number(p.get("t"))
            or type(p.get("seq")) is not int
            or type(p.get("stamp")) is not int
            or (
                old
                and (
                    p["seq"] <= old["seq"]
                    or p["t"] <= old["t"]
                    or p["stamp"] <= old["stamp"]
                )
            )
        ):
            self.stop("BAD_SEQUENCE", fatal=True)
            return
        if self.verify is not None and (self.stop_retry_at is not None
                                        or self.wait_reason45 in RPC_WAITS):
            # Track packet order only. A plan made before confirmed standstill
            # cannot count toward a fresh start or change the recovery binding.
            self.frame = p
            self.hits = 0
            return
        # Handoffs require a stop acknowledgment and a fresh start, never a
        # fabricated tracker ID for a search without a selected target.
        new57 = p.get("action57") if p.get("valid") else None
        prev57 = (old or {}).get("action57") if (old or {}).get("valid") else None
        if new57 and new57 != "ALIGN" and self.auto_task != p.get("task"):
            p = dict(p, valid=False, why="PAUSED", cmd=[0.0, 0.0, 0.0])
            new57 = None
        if (
            new57 == "BACKUP"
            and verified(p, self.brake_test, self.scan_enabled, self.max_forward)
            and (self.failed_reverse == (p["task"], new57, p["proof57"]["leg_seq"])
                 or (self.reverse_fault_task == p["task"] and not self.retry_packet(p)))
        ):
            p = dict(p, valid=False, why="NO_REVERSE_FEEDBACK", cmd=[0.0, 0.0, 0.0])
            new57 = None
        if (new57 == "BACKUP" and isinstance(p.get("proof57"), dict)
                and continuation_only(p["proof57"]) and not self.accepts(p)):
            p = dict(p, valid=False, why="BACKUP_NOT_ACTIVE", cmd=[0., 0., 0.])
            new57 = None
        if new57 == "SIDESTEP" and not self.accepts(p):
            p = dict(p, valid=False, why="SIDE_HOLD", cmd=[0., 0., 0.])
            new57 = None
        if new57 == "ALIGN" and (
            not self.accepts(p)
            or self.verify is not None
            or self.pending is not None
            or self.rechecking
            or (old and now - old["t"] > FRAME_MAX)
        ):
            self.event(
                "ALIGN_HOLD59",
                ref=(p.get("align57") or {}).get("ref")
                if isinstance(p.get("align57"), dict)
                else None,
                stopping=self.verify is not None,
            )
            p = dict(p, valid=False, why="TARGET_UNCERTAIN", cmd=[0.0, 0.0, 0.0])
            new57 = None
        if self.auto_task and self.auto_task == p.get("task"):
            if (
                self.active
                and (new57 != prev57 or (new57 == "BACKUP" and key(p) != self.session))
                and ({new57, prev57} & {"SCAN", "BACKUP", "VIEWPOINT", "SIDESTEP", "BYPASS"})
            ):
                if prev57 == "BACKUP" and not p.get("valid") and self.need_stop:
                    self.event("BACKUP_INTERRUPTED", next_seq=p["seq"], why=p.get("why"),
                               cause=p.get("blocked63") or p.get("why"),
                               leg_seq=self.walk57[0][2] if self.walk57 else None)
                # Invalid packets are stopped below with the underlying cause.
                # A depth hold alone would send zero without a stop acknowledgement.
                if self.can_handoff(self.session, p):
                    # Release the old session before the generic track-change
                    # check. Otherwise SCAN57 itself cancels the task.
                    self.stop("ACTION_HANDOFF", plan_pause=True)
                elif p.get("valid") or p.get("why") in SOFT_DEPTH_HOLD:
                    self.stop("ACTION_HANDOFF", release=False)
            if (
                self.wait34
                and self.wait34[0] != key(p)
                and self.can_handoff(self.wait34[0], p)
            ):
                self.wait34 = (key(p), now)
                self.hits = 0
        # Check the previous alignment before installing the NEXT measured
        # reference. A changed or interrupted session must still restart.
        old_align_ok = bool(
            prev57 == "ALIGN"
            and self.accepts(old)
            and self.active
            and self.verify is None
            and self.pending is None
            and not self.rechecking
            and 0 <= now - old["t"] <= FRAME_MAX
        )
        if "yaw44" in p and verified(p, self.brake_test, max_forward=self.max_forward):
            q = p["yaw44"]
            # A visual yaw recheck can only continue an existing motion session.
            if (
                not self.active
                or self.pending is not None
                or self.session != key(p)
                or not self.yaw_ref44
                or self.yaw_ref44[:3] != (key(p), q["ref"], p["goal"])
                or abs(p["t"] - self.yaw_ref44[3] - q["age"]) > 0.001
            ):
                p = dict(p, valid=False, why=q["cause"], cmd=[0.0, 0.0, 0.0])
        elif (
            "search43" not in p
            and verified(p, self.brake_test, max_forward=self.max_forward)
            and 0 <= now - p["t"] <= FRAME_MAX
            and new57 is None
            and p["why"] in ("NAV_DRIVE", "NAV_PIVOT")
        ):
            # An ALIGN consumes an earlier measured reference and can never renew it.
            self.yaw_ref44 = (key(p), p["seq"], p["goal"], p["t"])
        elif "yaw44" not in p and new57 != "ALIGN":
            self.yaw_ref44 = None
        # Bind each scan to this supervisor's last checked target packet.
        # Keep normal follow and search separate across handoffs.
        if self.scan_enabled and "search43" in p and p.get("task") != self.auto_task:
            # Cancellation can race a packet already in flight. Drop without arming.
            p = dict(p, valid=False, why="LOST", cmd=[0.0, 0.0, 0.0])
        if self.scan_enabled and p.get("task") == self.auto_task:
            if "search43" in p and p.get("valid"):
                if verified(p, None, True) and not self.accepts(p):
                    p = dict(p, valid=False, why="LOST", cmd=[0.0, 0.0, 0.0])
            elif (
                "yaw44" not in p
                and not new57
                and verified(p, None, max_forward=self.max_forward)
                and (not self.wait34 or key(p) == self.wait34[0])
                and (not self.active or key(p) == self.session)
            ):
                from seek43 import scan_style

                if 0 <= now - p["t"] <= FRAME_MAX:
                    self.scan_ref = (key(p), p["seq"], p["t"], p["goal"], scan_style(p))
            elif p.get("why") == "PERSON_CLOSE" and self.scan_ref:
                self.scan_ref = (*self.scan_ref[:4], "HOLD")
        self.frame = p
        if self.resume_by is not None and now >= self.resume_by:
            self.expire_recheck()
        if self.active and (
            key(p) != self.session
            or (
                old and (p["t"] - old["t"] > FRAME_MAX or now - old["t"] > PAIR_RECHECK)
            )
        ):
            visual_pause = (
                self.auto_task is not None
                and p.get("task") == self.auto_task
                and p.get("valid") is False
                and p.get("why") in VISUAL_WAIT
                and p.get("cmd") == [0.0, 0.0, 0.0]
            )
            detail = (
                p.get("why", "TARGET_LOST")
                if p.get("track") is None or visual_pause
                else "TARGET_CHANGED"
            )
            self.stop(detail if key(p) != self.session else "FRAME_GAP")
        # Only the installed frame can authorize the next command. tick()
        # still stops on expiry if a replacement has not arrived in time.
        if not 0 <= now - p["t"] <= FRAME_MAX:
            self.stop("FRAME_STALE")
            return
        if (
            self.wait34
            and self.auto_task is not None
            and self.auto_task == p.get("task")
            and p.get("valid") is False
            and p.get("why") == "REBOUND"
            and type(p.get("track")) is int
            and p["track"] > 0
            and p.get("cmd") == [0.0, 0.0, 0.0]
            and p["t"] > self.wait34[1]
        ):
            self.hits = 0
            self.scan_ref = None
            self.wait34 = (key(p), now)
            self.wait_reason45 = "REBOUND"
            self.event("REBOUND_WAIT", task=self.auto_task, track=p["track"])
        if (
            self.active
            and self.auto_task is not None
            and not p.get("valid")
            and p.get("why") in VISUAL_WAIT
            and p.get("cmd") == [0.0, 0.0, 0.0]
        ):
            # Keep the text task. Subsequent movement still requires fresh
            # verified frames, the same task, and a fresh service check.
            self.id_phase26 = self.resume_by = self.resume_after = None
            if (p["why"] == "IDENTITY_REVIEW" and p.get("overlap_hold63") is True
                    and self.need_stop and self.overlap_zero is None
                    and self.pending is None and self.verify is None and not self.brake_test
                    and old and old.get("why") in ("NAV_DRIVE", "NAV_PIVOT")
                    and self.accepts(old) and key(old) == key(p) == self.session
                    and p["seq"] == old["seq"] + 1 and abs(self.last[0]) <= MAX_V
                    and check_state(self.feedback, now) == "OK"):
                self.soft_hold(p["why"], overlap=True)
            elif p["why"] in SOFT_DEPTH_HOLD and self.overlap_zero is None:
                self.soft_hold(p["why"])
            else:
                self.stop(p["why"], release=False)
            return
        if (
            self.active
            and self.scan_enabled
            and "search43" in p
            and p.get("valid") is False
            and p.get("cmd") == [0.0, 0.0, 0.0]
            and p.get("why") in ("TRAJECTORY_BLOCKED", "UNKNOWN_GROUND")
        ):
            self.stop(p["why"], release=False)
            return
        if self.active and p.get("why") == "REID_RECHECK":
            stage = p.get("review26")
            steps = {
                None: ("LOST",),
                "LOST": ("LOST", "CONFIRM"),
                "CONFIRM": ("CONFIRM", "REBOUND"),
            }
            if (
                stage not in steps.get(self.id_phase26, ())
                or self.pending is not None
                or not old
                or p["seq"] != old["seq"] + 1
                or not 0.04 <= p["t"] - old["t"] <= 0.165
                or key(p) != self.session
                or p.get("valid") is not False
                or p.get("cmd") != [0.0, 0.0, 0.0]
                or not self.service
                or self.service.block()
                or check_state(self.feedback, now) != "OK"
            ):
                self.stop("IDENTITY_INTERRUPTED")
                return
            if self.id_phase26 is None:
                deadline = now + 1.60
                self.resume_by = min(self.resume_by or deadline, deadline)
                self.event("IDENTITY_PAUSE", track=p["track"])
            self.id_phase26 = stage
            self.stop("REID_RECHECK", release=False)
            return
        if self.active and self.id_phase26 in ("LOST", "CONFIRM"):
            self.stop("IDENTITY_INTERRUPTED")
            return
        if self.active and self.id_phase26 == "REBOUND" and self.accepts(p):
            self.id_phase26 = None
            self.event("IDENTITY_BACK", track=p["track"])
        if not self.accepts(p):
            why = p.get("why", "INVALID")
            if p.get("valid"):
                self.stop("INVALID_REQUEST", fatal=True)
            elif self.active:
                if why in TRANSIENT:
                    eligible = (
                        self.pending is None
                        and p.get("resume_eligible") is True
                        and key(p) == self.session
                        and p.get("track") is not None
                        and p.get("cmd") == [0.0, 0.0, 0.0]
                        and self.service
                        and not self.service.block()
                        and check_state(self.feedback, now) == "OK"
                    )
                    if eligible and not self.rechecking:
                        self.resume_by = now + RESUME_WINDOW
                        self.event("PAUSE_RECHECK", why=why)
                    self.stop(why, release=not eligible)
                else:
                    # Unknown zero-motion sensor/geometry failures must not erase
                    # operator intent. This does not make any such packet movable.
                    pause = (
                        p.get("task") == self.auto_task
                        and p.get("valid") is False
                        and p.get("cmd") == [0.0, 0.0, 0.0]
                        and key(p) == self.session
                    )
                    self.stop(
                        why,
                        release=self.pending is not None or why not in PAUSES,
                        plan_pause=pause,
                    )
            self.hits = 0
            return
        if self.wait34:
            if key(p) != self.wait34[0]:
                self.hits = 0
                self.wait_reason45 = "TARGET_CHANGED"
                return
            if self.wait_reason45 == "TARGET_CHANGED":
                self.wait_reason45 = "RECHECK"
            if (
                p["t"] <= self.wait34[1]
                or check_state(self.feedback, now) != "OK"
                or self.feedback["t"] < self.wait34[1]
                or not self.service
                or self.service.block()
            ):
                self.hits = 0
                return
        linked = (
            old
            and (old_align_ok if prev57 == "ALIGN" else self.accepts(old))
            and (not new57 or new57 != "SCAN" or old["cmd"][2] * p["cmd"][2] > 0)
            and ("search43" in old) == ("search43" in p)
            and (
                old.get("action57") == p.get("action57")
                or {old.get("action57"), p.get("action57")} <= {None, "ALIGN", "CENTER"}
            )
            and key(old) == key(p)
            and p["t"] - old["t"] <= FRAME_MAX
        )
        if self.rechecking or self.wait34:
            linked = bool(
                linked and p["seq"] == old["seq"] + 1 and p["t"] - old["t"] <= 0.165
                and (self.resume_after is None or old["t"] >= self.resume_after)
            )
        self.hits = self.hits + 1 if linked else 1
        if self.active and self.pending is not None:
            if (
                not linked
                or p["seq"] != old["seq"] + 1
                or now >= self.start_deadline
                or now - old["t"] > PAIR_RECHECK
                or self.still is None
                or check_state(self.feedback, now) != "OK"
                or not self.service
                or self.service.block()
            ):
                self.stop("START_INTERRUPTED")
                return
            if self.hits >= 3 and p["seq"] > self.pending:
                self.pending = None
                self.event("FOLLOW", track=p["track"])

    def ready_backup(self, p, now):
        """Called after accepts(). No extra stabilization for a settled, armed session."""
        if (not self.active or p.get("action57") != "BACKUP" or not self.retrace58
                or self.wait34 or self.rechecking or self.pending is not None
                or self.verify is not None or key(p) != self.session or not 0 <= now - p["t"] <= FRAME_MAX):
            return False
        if not self.need_stop:
            return now - p["t"] <= .18 and self.still is not None and now - self.still >= .32
        job = (p["task"], "BACKUP", p["proof57"]["leg_seq"])
        return self.last[0] < 0 and self.walk57 is not None and self.walk57[0] == job

    def reason(self):
        if self.fault:
            return self.fault
        if self.stop_retry_at is not None:
            return "STOP_ACK_WAIT"
        if self.verify is not None:
            return "CHECKING_STOP"
        now = self.clock()
        fail = check_state(self.feedback, now)
        if fail != "OK":
            return fail
        if self.service:
            fail = self.service.block()
            if fail:
                return fail
        if self.wait34 and self.hits < 3:
            # Retain session diagnostics, report the *current* reason for holding.
            q = self.frame
            if q and not 0 <= now - q["t"] <= FRAME_MAX:
                return "FRAME_STALE"
            if (
                q
                and 0 <= now - q["t"] <= FRAME_MAX
                and not q.get("valid")
                and q.get("why")
                in {
                    "PATH_BLOCKED",
                    "TRAJECTORY_BLOCKED",
                    "NO_REVERSE_FEEDBACK",
                    "UNKNOWN_GROUND",
                    "PROCESS_STALE",
                    "TWO_LAYERS",
                    "TARGET_OVERLAP",
                }
            ):
                return q["why"]
            return "WAIT_FRESH"
        if self.brake_test and self.trial_outcome and self.auto_task is None:
            return (
                "BRAKE_DONE"
                if self.trial_outcome == "BRAKE_SAMPLE"
                else "BRAKE_INTERRUPTED"
            )
        p = self.frame
        if not p or not 0 <= now - p["t"] <= FRAME_MAX:
            return "FRAME_STALE"
        if not self.accepts(p):
            return p.get("why", "INVALID")
        if self.pending is not None:
            return "STARTING"
        if self.rechecking:
            return "RECHECKING"
        if self.hits < 3 and not self.ready_backup(p, now):
            return "STABILIZING"
        if self.active:
            return p["why"]
        if self.still is None or now - self.still < 0.45:
            return "NOT_STILL"
        return "READY" if self.client is not None else "PREVIEW"

    def can_start(self):
        # Early F is permitted only on an already checked clear/hold frame.
        # Missing evidence or any obstacle rejects it, without a queued start.
        return bool(
            self.service
            and self.client is not None
            and not self.active
            and self.still is not None
            and self.clock() - self.still >= 0.45
            and self.frame
            and self.hits >= 1
            and self.accepts(self.frame)
            and self.reason() in ("READY", "STABILIZING")
        )

    def start(self, msg, measure, finished, automatic=False):
        if self.auto_enabled and not automatic:
            self.event("REJECT", why="AUTO_MODE")
            return

        def fresh():
            return (
                self.service
                and not self.active
                and self.can_start()
                and (not automatic or self.auto_task == self.frame["task"])
                and (
                    not self.wait34
                    or (
                        automatic
                        and key(self.frame) == self.wait34[0]
                        and self.hits >= 3
                        and self.frame["t"] > self.wait34[1]
                    )
                )
                and not finished()
                and msg.get("seq") == self.frame["seq"]
                and key(msg) == key(self.frame)
                and number(msg.get("t"))
                and 0 <= self.clock() - msg["t"] < FRAME_MAX
            )

        if not fresh():
            self.event("REJECT", why="START_NOT_READY")
            return
        self.service.refresh("start")
        measure()
        if not fresh():
            self.event("REJECT", why="START_RECHECK")
            return
        if self.wait34:
            self.event(
                "FRESH_BACK",
                track=self.frame["track"],
                wait_s=round(self.clock() - self.wait34[1], 3),
            )
            self.wait34 = self.wait_reason45 = None
        self.serial += 1
        self.active = True
        self.session = key(self.frame)
        self.pending = self.frame["seq"]
        self.start_deadline = msg["t"] + START_WINDOW
        if automatic and self.notice == "AUTO WAIT / FRESH DATA":
            self.notice = ""
        self.event(
            "START", task=self.session[0], track=self.session[1], automatic=automatic
        )
        # Auto path already has three verified frames and rechecked the service.
        if automatic and self.hits >= 3:
            self.pending = None
            self.event("FOLLOW", track=self.session[1])

    def tick(self):
        now = self.clock()
        if self.stop_retry_at is not None:
            self.retry_stop(now)
            return
        if self.resume_by is not None and now >= self.resume_by:
            self.expire_recheck()
        if self.verify is not None:
            if (
                self.still is not None
                and now - self.still >= (0.45 if self.extra_settle else 0.32)
                and check_state(self.feedback, now) == "OK"
            ):
                self.event("QUIET", delay=round(now - self.verify, 3))
                if self.reverse_retry and self.frame and "after" not in self.reverse_retry:
                    self.reverse_retry["after"] = self.frame["seq"]
                if self.wait34 and self.wait_reason45 in RPC_WAITS:
                    self.wait34 = self.wait34[0], now
                    self.hits = 0
                self.verify = None
                self.post_stop25 = False
                self.extra_settle = False
            elif now - self.verify > 2.0:
                self.verify = None
                self.stop("STOP_UNVERIFIED", fatal=True)
            else:
                if self.active:
                    reason = check_state(self.feedback, now)
                    if reason != "OK":
                        self.stop(reason)
                    elif not self.frame or now - self.frame["t"] > PAIR_RECHECK:
                        self.stop("FRAME_STALE")
                return
        if not self.active:
            return
        p = self.frame
        problem = check_state(self.feedback, now)
        if problem != "OK":
            self.stop(
                problem,
                fatal=problem
                in ("ATTITUDE", "FEEDBACK_LIMIT", "STATE_ERROR", "BAD_STATE"),
            )
            return
        if not p or not 0 <= now - p["t"] <= PAIR_RECHECK or key(p) != self.session:
            self.stop("FRAME_STALE")
            return
        if not self.service or self.service.block():
            self.stop(self.service.block() if self.service else "NO_SERVICE")
            return
        if now - p["t"] > FRAME_MAX:
            if self.rechecking and not self.need_stop:
                return  # Stopped, waiting for a new frame. PAIR_RECHECK still applies.
            self.stop(
                "FRAME_STALE", release=self.pending is not None or not self.accepts(p)
            )
            return
        if self.overlap_zero is not None:
            if self.feedback["t"] > self.overlap_zero and quiet(self.feedback):
                self.overlap_zero = None
                self.need_stop = False
            elif now - self.overlap_zero >= FRAME_MAX:
                self.stop("IDENTITY_REVIEW", release=False)
                return
            else:
                return
        if self.pending is not None:
            if now >= self.start_deadline or self.still is None:
                self.stop("START_TIMEOUT")
            return
        if not self.accepts(p) or (self.hits < 3 and not self.ready_backup(p, now)):
            if self.need_stop:
                self.stop("RECHECK", release=False)
            return
        if self.rechecking:
            if (
                self.still is None
                or now - self.still < 0.32
                or now - p["t"] > 0.18
                or key(p) != self.session
            ):
                return
            self.resume_by = self.resume_after = None
            self.event("RESUME", track=p["track"])
        if p.get("action57"):
            q = p["proof57"]
            a = p["action57"]
            f = self.feedback
            translating = a in ("VIEWPOINT", "BACKUP", "SIDESTEP", "BYPASS")
            from proof57 import current_pose_matches
            pose_ok = (current_pose_matches(f, q) if translating else
                       abs(math.remainder(f["heading"] - q["heading"], math.tau)) <= 0.13)
            if not pose_ok:
                self.stop("POSE_DISAGREEMENT", plan_pause=True)
                return
            if translating:
                xy = f["position"][:2]
                job = (p["task"], a, q.get("leg_seq"))
                if not self.walk57 or self.walk57[0] != job:
                    if a in ("BACKUP", "SIDESTEP") and self.need_stop:
                        self.stop("ACTION_HANDOFF", release=False)
                        return
                    if a == "VIEWPOINT" and self.view57 == p["task"]:
                        self.stop("VIEWPOINT_DONE", plan_pause=True)
                        return
                    # Leg renumbering cannot clear a stalled task's motion history.
                    if a == "BACKUP":
                        if self.reverse_fault_task == p["task"]:
                            if not self.retry_packet(p):
                                self.stop("NO_REVERSE_FEEDBACK", plan_pause=True)
                                return
                            self.event("BACKUP_RETRY", previous=q["retry_of63"], leg_seq=job[2],
                                       remaining=q["remaining"])
                            self.retried_task = p["task"]
                            self.reverse_retry = self.reverse_fault_task = self.reverse_watch = None
                        if not self.reverse_watch or self.reverse_watch.task != p["task"]:
                            self.reverse_watch = ReverseProgress(p["task"], xy, f["heading"])
                    self.walk57 = (job, xy, now, f["heading"], p["cmd"][1])
                    self.reverse_time = 0.0
                    if a == "VIEWPOINT":
                        self.view57 = p["task"]
                start, heading = self.walk57[1], self.walk57[3]
                back_m = (start[0] - xy[0]) * math.cos(heading) + (start[1] - xy[1]) * math.sin(heading)
                if a == "SIDESTEP":
                    elapsed = now - self.walk57[2]
                    side_m = (xy[1] - start[1]) * math.cos(heading) - (xy[0] - start[0]) * math.sin(heading)
                    progress = side_m * q["strip"]["sign"]
                    if (self.walk57[4] != p["cmd"][1] or abs(back_m) > 0.035
                            or abs(math.remainder(f["heading"] - heading, math.tau)) > 0.10
                            or not -0.015 <= progress < SIDE_DISTANCE
                            or elapsed > 2.7 or (elapsed > 1.5 and progress < 0.01)):
                        self.failed_side = job
                        self.stop("SIDE_LIMIT", plan_pause=True)
                        return
                if a == "BACKUP":
                    watch = self.reverse_watch
                    cause = watch.check(now, xy)
                    if cause:
                        self.reverse_fault_task = watch.task
                        self.failed_reverse = job
                        self.reverse_retry = None
                        if (cause in ("CONTINUOUS_NO_PROGRESS", "RESTART_NO_PROGRESS")
                                and self.need_stop and self.retried_task != watch.task
                                and self.retrace58 and q.get("trail58")):
                            self.reverse_retry = dict(task=watch.task, owner=key(p)[1], leg=job[2],
                                                      epoch=q["trail58"]["epoch"], position=q["position"],
                                                      heading=q["heading"], remaining=q["remaining"])
                        self.event("BACKUP_STALLED", leg_seq=job[2], cause=cause,
                                   replan=self.reverse_retry is not None, **watch.stats())
                        self.stop("NO_REVERSE_FEEDBACK", plan_pause=True)
                        return
                    if watch.back_m >= .01:
                        self.event("BACKUP_PROGRESS", leg_seq=job[2], leg_m=round(back_m, 4),
                                   **watch.stats())
                        self.reverse_watch = ReverseProgress(watch.task, xy, f["heading"])
                        if watch.last_t is not None:
                            self.reverse_watch.sent(now, watch.vx, p["cmd"][0])
                duration, distance_limit = (18., BYPASS_LIMIT) if a == "BYPASS" else (
                    5., REVERSE_DISTANCE if a == "BACKUP" else .14 if a == "VIEWPOINT" else .20)
                elapsed = self.reverse_elapsed(now) if a == "BACKUP" else now - self.walk57[2]
                if elapsed > duration or math.dist(xy, self.walk57[1]) >= distance_limit:
                    if a == "BACKUP":
                        self.failed_reverse = job
                    self.stop("STEP_LIMIT", plan_pause=True)
                    return
        if "search43" in p:
            from seek43 import wrap, span

            q = p["search43"]
            SPAN = span(q)
            offset = q["offset"] + wrap(self.feedback["heading"] - q["heading"])
            if (
                abs(offset) > SPAN + 0.12
                or math.copysign(1, p["cmd"][2]) * offset >= SPAN
            ):
                self.stop("LOST")
                return
        if not any(p["cmd"]):
            if self.need_stop:
                self.stop("AT_DISTANCE", release=False)
            return
        if self.brake_test and self.trial_start is not None:
            if self.plateau is not None and now - self.plateau >= 0.50:
                self.stop("BRAKE_SAMPLE")
                return
            if now - self.trial_start >= (3.2 if self.brake_test > MAX_V else 2.0):
                self.stop("BRAKE_INCOMPLETE")
                return
        if now - self.sent < MOVE_INTERVAL_S:
            return
        # Scale linear components together so a change of path cannot cut across a blocked arc.
        x, y, w = p["cmd"]
        dt = min(0.10, now - self.sent)
        norm = math.hypot(x, y)
        if norm:
            scale = min(1.0, (math.hypot(*self.last[:2]) + 0.32 * dt) / norm)
        else:
            scale = 1.0
        if w:
            prior = abs(self.last[2]) if self.last[2] * w > 0 else 0.0
            # A change of steering sign limits both v and w. Only a verified
            # wide detour can use a faster ramp, below the planner's 0.9 rad/s².
            yaw_accel = YAW_ACCEL
            if (
                self.max_forward > MAX_V and not p.get("action57") and p.get("why") == "NAV_DRIVE"
                and NEAR_V_MPS < x <= .45 and abs(w) <= .20
                and p["distance"] >= 1.5
                and p["corridor38"].get("detour63") is True
                and p["corridor38"]["width_m"] >= .50
            ):
                yaw_accel = WIDE_DETOUR_YAW_ACCEL
            scale = min(scale, (prior + yaw_accel * dt) / abs(w))
        x, y, w = x * scale, y * scale, w * scale
        if abs(w) > 0.07:
            sign = 1 if w > 0 else -1
            if self.yaw_check is None or self.yaw_check[2] != sign:
                self.yaw_check = (now, self.feedback["heading"], sign)
            t, base, _ = self.yaw_check
            d = self.feedback["heading"] - base
            delta = sign * math.atan2(math.sin(d), math.cos(d))
            if delta < -0.065 or (now - t > 1.5 and delta < 0.012):
                self.stop(
                    "WRONG_DIRECTION" if delta < 0 else "NO_TURN_FEEDBACK", fatal=True
                )
                return
            if now - t > 1.5:
                self.yaw_check = (now, self.feedback["heading"], sign)
        else:
            self.yaw_check = None
        if self.brake_test:
            if self.trial_start is None:
                self.trial_start = now
            if x < self.brake_test * 0.95:
                self.plateau = None
            elif self.plateau is None:
                self.plateau = now
        self.reverse_time = self.reverse_elapsed(now)
        self.need_stop = True
        self.moves += 1
        if x or y:
            self.translations += 1
        self.sent = now
        self.last = (x, y, w)
        try:
            code = self.client.Move(float(x), float(y), float(w))
        except Exception:
            code = None
        delay = self.clock() - now
        # SDK 3104 means missing reply, not proof the Move was discarded.
        # Never retry Move. Always issue StopMove, require confirmed quiet,
        # then start a new session with the same task/track if still valid.
        if (
            type(code) is int
            and code == 3104
            and self.auto_enabled
            and not self.brake_test
            and self.session
            and self.session[0] == self.auto_task
            and not self.fault
        ):
            self.stop("MOVE_RPC_TIMEOUT")
        elif type(code) is not int or code != 0 or delay > 0.115:
            self.stop("MOVE_RPC_ERROR", fatal=True)
        elif x < 0 and p.get("action57") == "BACKUP":
            self.reverse_watch.sent(now, x, p["cmd"][0])
            if p["proof57"].get("trail58"):
                self.started_reverse63 = reverse_binding(p)
        elif (x or y or w) and p.get("action57") != "BACKUP":
            # Acknowledged motion on another trajectory (including pure
            # yaw) invalidates both the old origin and its longitudinal axis.
            # Stops, rejected plans and changes of leg number do not.
            if self.reverse_watch is not None:
                self.event("BACKUP_REFERENCE_END", action=p.get("action57") or p["why"])
            self.reverse_watch = self.started_reverse63 = None
            if p.get("why") == "NAV_DRIVE" or (self.walk57 and self.walk57[0][1] == "BACKUP"):
                self.walk57 = None
                self.reverse_time = 0.
            if self.reverse_retry:
                self.reverse_retry = self.reverse_fault_task = None
        self.event(
            "MOVE",
            cmd=[x, y, w],
            ms=round(delay * 1000, 2),
            code=code if type(code) is int else None,
        )


def supervise(
    sock,
    source,
    client,
    out,
    meta,
    finished,
    allow_low=False,
    short_goal=None,
    auto_follow=False,
    brake_test=None,
    auto_search=False,
    auto_low=False,
    max_forward=MAX_V,
    allow_reverse=False,
    rear_trail=False,
    allow_sidestep=False,
    search_step=False,
):
    with (
        (out / "drive_events.jsonl").open("x", buffering=1) as log,
        (out / "sport_state.jsonl").open("x", buffering=1) as states,
    ):
        meta.update(
            auto_cancel_reasons45={},
            stop_reasons={},
            disarm_reasons={},
            wait_fresh34=0,
            fresh_back34=0,
            move_timeout35=0,
            xy_limit_mps=MAX_SPEED_XY,
            over_xy_limit_samples=0,
            peak_speed_xy=0.0,
        )

        def event(data):
            emit(log, **data)
            if data["event"] == "AUTO_CANCEL":
                counts = meta["auto_cancel_reasons45"]
                counts[data["why"]] = counts.get(data["why"], 0) + 1
            if data["event"] == "WAIT_FRESH":
                meta["wait_fresh34"] += 1
            if data["event"] == "FRESH_BACK":
                meta["fresh_back34"] += 1
            if data["event"] == "MOVE" and data.get("code") == 3104:
                meta["move_timeout35"] += 1
            if data["event"] in ("STOP", "DISARM"):
                counters = meta[data["event"].lower() + "_reasons"]
                counters[data["why"]] = counters.get(data["why"], 0) + 1
            if data["event"] not in ("MOVE", "SERVICE"):
                print("AS2", data, flush=True)

        c = Guard(
            client,
            event,
            short_goal=short_goal,
            auto_follow=auto_follow,
            brake_test=brake_test,
            auto_search=auto_search,
            allow_reverse=allow_reverse,
            allow_sidestep=allow_sidestep,
            rear_trail=rear_trail,
            search_step=search_step,
            auto_low=auto_low,
            max_forward=max_forward,
        )
        if client is not None:
            c.service = Service(c, meta, allow_low)
        sock.setblocking(False)
        sent = -1.0

        def measure():
            f = source.read()
            if f is None:
                return
            if c.feedback:
                meta["max_state_gap_s"] = max(
                    meta["max_state_gap_s"], f["t"] - c.feedback["t"]
                )
            c.state(f)
            meta["observations"] += 1
            meta["peak_speed_xy"] = max(meta["peak_speed_xy"], f["speed"])
            meta["over_xy_limit_samples"] += int(f["speed"] > MAX_SPEED_XY)
            emit(states, **f)

        def report(force):
            nonlocal sent
            now = time.monotonic()
            if not force and now - sent < 0.045:
                return
            f = c.feedback
            a = dict(
                why=c.reason(),
                settling_for64=c.settling_for64 if c.verify is not None else None,
                fault35=c.fault,
                waiting35=c.wait34 is not None,
                can_start=c.can_start() and not c.auto_enabled,
                auto_enabled=c.auto_enabled,
                scan_enabled=c.scan_enabled,
                auto_low44=c.auto_low44,
                max_forward=c.max_forward,
                brake_test=c.brake_test,
                trial_outcome=c.trial_outcome,
                auto_task=c.auto_task,
                auto_off_reason45=c.off45,
                wait_reason45=c.wait_reason45,
                clear_count=min(3, c.hits),
                t=now,
                active=c.active,
                recovering=c.rechecking or c.wait34 is not None,
                seq=c.frame["seq"] if c.frame else 0,
                mode=f["mode"] if f else None,
                cmd=list(c.last),
                moving57=bool(c.need_stop and now - c.sent <= 0.18),
                reverse_replan63=c.reverse_replan(),
                reverse_hold63=bool(c.auto_task and c.reverse_fault_task == c.auto_task
                                    and c.reverse_retry is None),
                inactive_leg63=(c.frame["proof57"].get("leg_seq") if c.frame
                                and c.frame.get("why") == "BACKUP_NOT_ACTIVE"
                                and isinstance(c.frame.get("proof57"), dict) else None),
                session57=c.session,
                moves=c.moves,
                stops=c.stops,
                speed=f["speed"] if f else None,
                notice=c.notice if now < c.until else "",
            )
            if c.service:
                a.update(
                    gear=c.service.state.get("speed_level"),
                    can_low=c.service.can_low(),
                    block=c.service.block(),
                )
            try:
                sock.send(json.dumps(a, allow_nan=False).encode())
                sent = now
            except BlockingIOError:
                if c.active:
                    c.stop("HOST_NOT_READING")

        try:
            while not finished():
                measure()
                force = False
                if select.select([sock], [], [], 0.007)[0]:
                    for _ in range(24):
                        try:
                            b = sock.recv(8192)
                        except BlockingIOError:
                            break
                        if not b:
                            meta["host_disconnected"] = True
                            return
                        msg = json.loads(b)
                        op = msg["op"]
                        force = True
                        if op == "exit":
                            return
                        if op == "cancel":
                            c.stop("OPERATOR")
                        elif op == "capture_error":
                            c.stop("CAPTURE_ERROR", fatal=True)
                        elif op == "new_task":
                            c.new_task(msg.get("task"))
                        elif op == "frame":
                            c.view(msg["data"])
                        elif op == "start":
                            c.start(msg, measure, finished)
                        elif op == "low" and c.service and allow_low:
                            c.service.select_low(msg, measure, finished)
                        else:
                            c.event("REJECT", why="UNSUPPORTED_INPUT")
                measure()
                if finished():
                    break
                if force and c.auto_enabled:
                    c.auto_start(measure, finished)
                c.tick()
                report(force)
                if c.service:
                    if c.active and time.monotonic() - c.service.checked >= 0.75:
                        c.service.refresh("follow")
                        measure()
                        if c.service.block():
                            reason = c.service.block()
                            if (
                                reason == "GET_STATE_ERROR"
                                and c.service.state.get("code") == 3104
                                and c.auto_enabled
                                and not c.brake_test
                            ):
                                reason = "SERVICE_RPC_TIMEOUT"
                            c.stop(reason)
                    else:
                        c.service.poll()
        except (BrokenPipeError, ConnectionResetError):
            meta["host_disconnected"] = True
        finally:
            try:
                c.stop(
                    "HOST_LINK_LOST" if meta.get("host_disconnected") else "SESSION_END"
                )
                t = time.monotonic() + 2.12
                while c.verify is not None and time.monotonic() < t:
                    measure()
                    c.tick()
                    time.sleep(0.01)
            finally:
                meta.update(
                    move_count=c.moves,
                    stop_count=c.stops,
                    linear_requests=c.translations,
                    sessions=c.serial,
                    fault=c.fault,
                    stop_wait_incomplete=c.verify is not None,
                    duplicate_samples=source.repeats,
                )
