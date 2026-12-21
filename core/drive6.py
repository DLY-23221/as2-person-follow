"""Dedicated AS2 SDK process. Motion requires a fresh local target, explicit task intent and continuous feedback."""

from __future__ import annotations
import json, math, select, time
from limits6 import MOVING_W, FB_MAX, FRAME_MAX, MAX_V, MAX_W, MAX_Y, check_state, number, quiet
from limits6 import (
    FORWARD46,
    horizon46,
    cap46,
    MAX_SPEED_XY,
    BRAKE_SPEEDS,
    CLOSE_MIN,
    CLOSE_SPEED,
    probe24,
)
from service54 import Service
from wire43 import emit

ZERO = (0.0, 0.0, 0.0)
# Keep the operator's selection through one late pair, never an old velocity.
# The movement deadline remains FRAME_MAX, and a measurement gap > FRAME_MAX disarms.
PAIR_RECHECK = 0.34
START_WINDOW = 0.60
# Time for a short interruption, StopMove verification and 3 fresh frames.
RESUME_WINDOW = 0.90
TRANSIENT = {"PROCESS_STALE", "UNKNOWN_GROUND"}
# Task intent may outlive a visual interruption. A new session still needs
# a verified current target, fresh data, a clear trajectory and low gear.
VISUAL_WAIT = {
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
    "NO_SUPPORT",
    "SMALL",
    "BODY_CROP",
    "EDGE_CROP",
    "TWO_LAYERS",
    "WIDE_DEPTH",
    "POSSIBLE_WALL",
}
PAUSES = {
    "AUTO_RECHECK",
    "TARGET_OVERLAP",
    "TRAJECTORY_BLOCKED",
    "PATH_BLOCKED",
    "FLOOR_UNKNOWN",
    "BODY_BLOCKED",
    "PERSON_CLOSE",
    "RANGE_UNCERTAIN",
    "NO_FLOOR",
    "SPARSE",
    "LOW_COVERAGE",
    "MIXED_DEPTH",
    "LOW_SHARED_SUPPORT",
    "PROJECTION_DISAGREEMENT",
}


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
HARD45 = {
    "ATTITUDE",
    "FEEDBACK_LIMIT",
    "BAD_STATE",
    "STATE_ERROR",
    "NEED_MODE_3",
    "BAD_SEQUENCE",
    "GOAL_MISMATCH",
    "INVALID_REQUEST",
    "BAD_TASK",
    "MIXED_SCAN",
    "PLAN_INVALID",
    "OPERATOR",
    "SESSION_END",
    "HOST_LINK_LOST",
    "HOST_NOT_READING",
    "SERVICE_GAIT",
    "SERVICE_MODE",
    "SERVICE_BUSY",
    "UNKNOWN_SPEED",
    "NEED_LOW",
    "STOP_NOT_ACKNOWLEDGED",
    "STOP_UNVERIFIED",
    "MOVE_RPC_ERROR",
    "WRONG_DIRECTION",
    "NO_TURN_FEEDBACK",
}


def key(p):
    return p.get("task"), p.get("track")


def verified(p, brake_test=None, auto_search=False, max_forward=MAX_V):
    if max_forward not in FORWARD46 or (brake_test and max_forward != MAX_V):
        return False
    if "yaw44" in p or p.get("why") == "ALIGN_REVIEW":
        q = p.get("yaw44")
        cmd = p.get("cmd")
        return bool(
            isinstance(q, dict)
            and "search43" not in p
            and brake_test is None
            and p.get("trial37") is None
            and p.get("valid") is True
            and p.get("why") == "ALIGN_REVIEW"
            and p.get("route") == "ROTATE_CLEAR"
            and all(type(p.get(k)) is int and p[k] > 0 for k in ("task", "track", "seq", "stamp"))
            and all(number(p.get(k)) for k in ("t", "goal", "gap_ms", "error_px", "reach"))
            and p.get("distance") is None
            and CLOSE_MIN <= p["goal"] <= 3.0
            and (p["goal"] < 1.5) == (p.get("close24") is True)
            and 0 <= p["gap_ms"] <= 50
            and p["reach"] == 0
            and 29 < abs(p["error_px"]) <= 960
            and isinstance(cmd, list)
            and len(cmd) == 3
            and all(number(x) for x in cmd)
            and cmd == [0.0, 0.0, math.copysign(0.07, p["error_px"])]
            and p.get("checked") == cmd
            and p.get("sweep17") == "CLEAR"
            and type(q.get("ref")) is int
            and 0 < q["ref"] < p["seq"]
            and number(q.get("age"))
            and 0 < q["age"] <= FRAME_MAX
            and number(q.get("front"))
            and q["front"] > max(p["goal"] + 0.1, 1.23 if p["goal"] >= 1.5 else CLOSE_MIN)
            and q.get("cause") in ("RANGE_MISMATCH", "WIDE_DEPTH", "MIXED_DEPTH", "TWO_LAYERS")
        )
    if "search43" in p:
        from seek43 import valid_turn

        return bool(auto_search and brake_test is None and valid_turn(p))
    limit = max_forward if brake_test is None else brake_test
    if p.get("trial37") != brake_test or limit not in BRAKE_SPEEDS:
        return False
    if (
        p.get("valid") is not True
        or not all(type(p.get(k)) is int and p[k] > 0 for k in ("task", "track", "seq", "stamp"))
        or not all(number(p.get(k)) for k in ("t", "goal", "distance", "error_px", "gap_ms", "reach"))
        or not CLOSE_MIN <= p["goal"] <= 3.0
        or (p["goal"] < 1.5) != (p.get("close24") is True)
        or not (CLOSE_MIN if p["goal"] < 1.5 else 1.23) <= p["distance"] <= 6
        or abs(p["error_px"]) > 960
        or not 0 <= p["gap_ms"] <= 50
    ):
        return False
    cmd = p.get("cmd")
    if type(cmd) not in (list, tuple) or len(cmd) != 3 or not all(number(v) for v in cmd):
        return False
    if p.get("checked") != list(cmd) or p.get("sweep17") != ("CLEAR" if any(cmd) else "HOLD"):
        return False
    x, y, w = cmd
    if brake_test and (w != 0 or y != 0 or x <= 0 or p["distance"] < 2.5 or p["why"] != "APPROACH"):
        return False
    if p["goal"] < 1.5 and p["distance"] < 1.5 and (x > CLOSE_SPEED or abs(w) > 0.07):
        return False
    if not (
        0 <= x <= limit and abs(y) <= MAX_Y and math.hypot(x, y) <= limit + 0.000002 and abs(w) <= MAX_W
    ):
        return False
    if x and abs(w) > MOVING_W:
        return False
    if (x or w) and p["goal"] < 1.5 and p["distance"] <= p["goal"] + 0.055:
        return False
    proof = p.get("corridor38")
    if proof is not None:
        if (
            not isinstance(proof, dict)
            or proof.get("cmd") != list(cmd)
            or proof.get("probe_m") != p["reach"]
            or not number(proof.get("width_m"))
            or proof["width_m"] < 0.42
        ):
            return False
    if x > MAX_V:
        if (
            not proof
            or p["route"] != "DIRECT"
            or p["why"] != "APPROACH"
            or w
            or y
            or abs(p["error_px"]) > 29
            or proof.get("direct") != "CLEAR"
            or proof.get("kind") != ("TARGET" if brake_test else "CATCH")
            or p["reach"] < horizon46(x, p["goal"], p["distance"])
            or (not brake_test and x > cap46(p["goal"], p["distance"]))
        ):
            return False
    if "pivot46" in p:
        q = p["pivot46"]
        return (
            not brake_test
            and isinstance(q, dict)
            and q.get("cmd") == list(cmd)
            and q.get("sweep") == "CLEAR"
            and not x
            and not y
            and 0 < abs(w) <= 0.14
            and p["reach"] == 0
            and p["route"] == "ROTATE_CLEAR"
            and p["why"] == "ALIGN_BLOCKED"
            and p["distance"] > p["goal"] + 0.05
            and abs(p["error_px"]) <= 338
            and all(number(q.get(i)) for i in ("left", "right", "budget", "yaw"))
            and 0 < q["budget"] <= 0.324
            and abs(q["yaw"]) <= 0.30
            and (q["left"] - q["right"]) * w > 0
        )
    if p.get("route") == "DETOUR" or p.get("why") == "DETOUR":
        if brake_test or x <= 0 or p.get("route") != p.get("why") or proof is None or abs(w) > x + 1e-6:
            return False
        if proof.get("kind") == "CURVE48":
            extra = proof.get("guide48")
            if (
                not isinstance(extra, dict)
                or extra.get("source") not in ("OBSERVED", "PREFERENCE")
                or extra.get("extension") != "CLEAR"
                or not number(extra.get("look_m"))
                or not p["reach"] <= extra["look_m"] <= 1.0
                or not number(extra.get("width_m"))
                or extra["width_m"] < 0.42
                or type(extra.get("side")) is not int
                or extra["side"] not in (-1, 1)
                or not 0 < x <= 0.18
                or y != 0
                or w != x * extra["side"]
                or p["distance"] < 1.5
                or abs(p["error_px"]) > 240
            ):
                return False
        elif proof.get("kind") == "EARLY":
            q = proof.get("early46")
            if (
                proof.get("direct") != "CLEAR"
                or not isinstance(q, dict)
                or q.get("extension") not in ("CLEAR", "UNKNOWN_GROUND")
                or not all(number(q.get(i)) for i in ("base", "gain", "look_m"))
                or not (
                    0 <= q["base"] < 0.68 and q["gain"] >= 0.015 and p["reach"] <= q["look_m"] <= 1.05
                )
            ):
                return False
        elif proof.get("kind") != "BYPASS" or proof.get("direct") not in (
            "TRAJECTORY_BLOCKED",
            "UNKNOWN_GROUND",
        ):
            return False
    elif w and (p["error_px"] * w <= 0 or abs(p["error_px"]) < 17):
        return False
    if x or y:
        return (
            p["why"] in ("APPROACH", "APPROACH_TURN", "DETOUR")
            and p["route"] in ("DIRECT", "DETOUR")
            and x > 0
            and abs(y) <= 1.41 * x
            and p["reach"] >= probe24(p["goal"], p["distance"])
            and p["distance"] > p["goal"] + 0.05
            and abs(p["error_px"]) <= 338
        )
    if w:
        return p["why"] in ("ALIGN_ONLY", "ALIGN_DEPTH", "ALIGN_BLOCKED") and p["route"] in (
            "ROTATE_CLEAR",
            "TRAJECTORY_BLOCKED",
            "PATH_BLOCKED",
            "FLOOR_UNKNOWN",
        )
    return (
        p["why"] == "AT_DISTANCE"
        and p["route"] == "ROTATE_CLEAR"
        and p["distance"] <= p["goal"] + (0.10 if p["goal"] < 1.5 else 0.16)
    )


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
    ):
        if brake_test is not None and brake_test not in BRAKE_SPEEDS:
            raise ValueError("invalid brake speed")
        if max_forward not in FORWARD46 or (brake_test and max_forward != MAX_V):
            raise ValueError("invalid speed profile")
        self.max_forward = max_forward
        self.brake_test = brake_test
        self.trial_outcome = None
        self.trial_start = self.plateau = None
        self.auto_enabled = bool(auto_follow and client is not None)
        self.yaw_ref44 = None
        self.auto_low44 = bool(self.auto_enabled and auto_low and brake_test is None)
        self.scan_enabled = bool(auto_search and self.auto_enabled and brake_test is None)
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
        self.feedback = self.frame = self.fault = self.pending = self.verify = self.still = None
        self.active = self.need_stop = False
        self.session = None
        self.start_deadline = -1.0
        self.moves = self.stops = self.translations = self.hits = self.serial = 0
        self.last = ZERO
        self.sent = -10.0
        self.notice = ""
        self.until = -1.0
        self.service = None
        self.resume_by = None
        self.yaw_check = None

    def accepts(self, p):
        if not verified(p, self.brake_test, self.scan_enabled, self.max_forward):
            return False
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
            if self.still is None:
                self.still = f["t"]
        else:
            self.still = None

    def cancel_task45(self, why):
        previous = self.auto_task
        self.auto_task = self.scan_ref = self.wait34 = self.wait_reason45 = None
        if previous is not None:
            self.off45 = why
            self.event("AUTO_CANCEL", why=why, task=previous)

    def stop(self, why, release=True, fatal=False, *, plan_pause=False):
        was = self.active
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
            and (timeout or why in RECOVER45 or (plan_pause and why not in HARD45))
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
        elif fatal or why == "OPERATOR" or (release and why not in VISUAL_WAIT and why not in PAUSES):
            self.cancel_task45(why)
        if self.auto_task is None:
            self.scan_ref = None
            self.wait34 = None
        if release or fatal:
            self.yaw_ref44 = None
            self.id_phase26 = None
            self.post_stop25 = False
            self.extra_settle = False
            self.resume_by = None
            self.active = False
            self.pending = None
            self.session = None
        moving = self.need_stop
        self.need_stop = False
        self.hits = 0
        self.last = ZERO
        self.yaw_check = None
        if moving:
            request_t = self.clock()
            code = None
            for attempt in range(1, 4):
                self.stops += 1
                try:
                    code = self.client.StopMove()
                except Exception:
                    code = None
                if type(code) is int and code == 0:
                    break
            ok = type(code) is int and code == 0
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
                collision33=self.frame.get("collision33")
                if self.frame and why == "TRAJECTORY_BLOCKED"
                else None,
                acknowledged=ok,
                attempts=attempt,
                code=code if type(code) is int else None,
                request_t=request_t,
                rpc_ms=round((self.clock() - request_t) * 1000, 3),
            )
            if not ok:
                fatal = True
                why = "STOP_NOT_ACKNOWLEDGED"
                self.active = False
                self.session = None
        if was and not self.active:
            self.event("DISARM", why=why, retained_task=self.auto_task if not fatal else None)
        if fatal:
            self.cancel_task45(why)
            self.fault = why
            self.event("FAULT", why=why)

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
                self.service.select_low(dict(seq=p["seq"], t=p["t"]), measure, finished, automatic=True)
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

    def expire_recheck(self):
        # Expire the motion session, never the operator's still-current automatic
        # target. Fresh feedback, quiet state, service and plan checks run again.
        if (
            self.auto_task is not None
            and self.session
            and self.session[0] == self.auto_task
            and not self.fault
            and not self.need_stop
        ):
            self.stop("AUTO_RECHECK", release=True)
        else:
            self.stop("RECOVERY_TIMEOUT")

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
        if (
            not number(p.get("t"))
            or type(p.get("seq")) is not int
            or type(p.get("stamp")) is not int
            or (old and (p["seq"] <= old["seq"] or p["t"] <= old["t"] or p["stamp"] <= old["stamp"]))
        ):
            self.stop("BAD_SEQUENCE", fatal=True)
            return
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
            and p["why"] != "AT_DISTANCE"
        ):
            self.yaw_ref44 = (key(p), p["seq"], p["goal"], p["t"])
        elif "yaw44" not in p:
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
            or (old and (p["t"] - old["t"] > FRAME_MAX or now - old["t"] > PAIR_RECHECK))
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
        elif self.active and old and now - old["t"] > FRAME_MAX and self.need_stop:
            self.stop("FRAME_STALE", release=False)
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
            self.id_phase26 = self.resume_by = None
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
            steps = {None: ("LOST",), "LOST": ("LOST", "CONFIRM"), "CONFIRM": ("CONFIRM", "REBOUND")}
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
                    if eligible and self.resume_by is None:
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
                        why, release=self.pending is not None or why not in PAUSES, plan_pause=pause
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
            and self.accepts(old)
            and ("search43" in old) == ("search43" in p)
            and key(old) == key(p)
            and p["t"] - old["t"] <= FRAME_MAX
        )
        if self.resume_by is not None or self.wait34:
            linked = bool(linked and p["seq"] == old["seq"] + 1 and p["t"] - old["t"] <= 0.165)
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

    def reason(self):
        if self.fault:
            return self.fault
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
            return "WAIT_FRESH"
        if self.brake_test and self.trial_outcome and self.auto_task is None:
            return "BRAKE_DONE" if self.trial_outcome == "BRAKE_SAMPLE" else "BRAKE_INTERRUPTED"
        p = self.frame
        if not p or not 0 <= now - p["t"] <= FRAME_MAX:
            return "FRAME_STALE"
        if not self.accepts(p):
            return p.get("why", "INVALID")
        if self.pending is not None:
            return "STARTING"
        if self.resume_by is not None:
            return "RECHECKING"
        if self.hits < 3:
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
                "FRESH_BACK", track=self.frame["track"], wait_s=round(self.clock() - self.wait34[1], 3)
            )
            self.wait34 = self.wait_reason45 = None
        self.serial += 1
        self.active = True
        self.session = key(self.frame)
        self.pending = self.frame["seq"]
        self.start_deadline = msg["t"] + START_WINDOW
        if automatic and self.notice == "AUTO WAIT / FRESH DATA":
            self.notice = ""
        self.event("START", task=self.session[0], track=self.session[1], automatic=automatic)
        # Auto path already has three verified frames and rechecked the service.
        if automatic and self.hits >= 3:
            self.pending = None
            self.event("FOLLOW", track=self.session[1])

    def tick(self):
        now = self.clock()
        if self.resume_by is not None and now >= self.resume_by:
            self.expire_recheck()
        if self.verify is not None:
            if (
                self.still is not None
                and now - self.still >= (0.45 if self.extra_settle else 0.32)
                and check_state(self.feedback, now) == "OK"
            ):
                self.event("QUIET", delay=round(now - self.verify, 3))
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
                problem, fatal=problem in ("ATTITUDE", "FEEDBACK_LIMIT", "STATE_ERROR", "BAD_STATE")
            )
            return
        if not p or not 0 <= now - p["t"] <= PAIR_RECHECK or key(p) != self.session:
            self.stop("FRAME_STALE")
            return
        if not self.service or self.service.block():
            self.stop(self.service.block() if self.service else "NO_SERVICE")
            return
        if now - p["t"] > FRAME_MAX:
            if self.resume_by is not None and not self.need_stop:
                return  # Stopped, waiting for a new frame. PAIR_RECHECK still applies.
            self.stop("FRAME_STALE", release=self.pending is not None or not self.accepts(p))
            return
        if self.pending is not None:
            if now >= self.start_deadline or self.still is None:
                self.stop("START_TIMEOUT")
            return
        if not self.accepts(p) or self.hits < 3:
            if self.need_stop:
                self.stop("RECHECK", release=False)
            return
        if self.resume_by is not None:
            if (
                self.still is None
                or now - self.still < 0.32
                or now - p["t"] > 0.18
                or key(p) != self.session
            ):
                return
            self.resume_by = None
            self.event("RESUME", track=p["track"])
        if "search43" in p:
            from seek43 import wrap, span

            q = p["search43"]
            SPAN = span(q)
            offset = q["offset"] + wrap(self.feedback["heading"] - q["heading"])
            if abs(offset) > SPAN + 0.12 or math.copysign(1, p["cmd"][2]) * offset >= SPAN:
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
        if now - self.sent < 0.049:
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
            scale = min(scale, (prior + 0.45 * dt) / abs(w))
        x, y, w = x * scale, y * scale, w * scale
        if abs(w) > 0.07:
            sign = 1 if w > 0 else -1
            if self.yaw_check is None or self.yaw_check[2] != sign:
                self.yaw_check = (now, self.feedback["heading"], sign)
            t, base, _ = self.yaw_check
            d = self.feedback["heading"] - base
            delta = sign * math.atan2(math.sin(d), math.cos(d))
            if delta < -0.065 or (now - t > 1.5 and delta < 0.012):
                self.stop("WRONG_DIRECTION" if delta < 0 else "NO_TURN_FEEDBACK", fatal=True)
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
        self.event(
            "MOVE", cmd=[x, y, w], ms=round(delay * 1000, 2), code=code if type(code) is int else None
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
                meta["max_state_gap_s"] = max(meta["max_state_gap_s"], f["t"] - c.feedback["t"])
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
                recovering=c.resume_by is not None or c.wait34 is not None,
                seq=c.frame["seq"] if c.frame else 0,
                mode=f["mode"] if f else None,
                cmd=list(c.last),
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
                c.stop("HOST_LINK_LOST" if meta.get("host_disconnected") else "SESSION_END")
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
