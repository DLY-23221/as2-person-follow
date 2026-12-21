"""AS2 1.0.0.1 GetState preflight. Both automatic and manual selection require fresh stationary feedback and readback."""

from __future__ import annotations

import time

from limits6 import FRAME_MAX, check_state, number, quiet

FIELDS = ("process_state", "fsm_id", "fsm_name", "speed_level")
CHECKS = (
    ("fsm_id", "3", "SERVICE_MODE"),
    ("fsm_name", "NORMAL_WALK", "SERVICE_GAIT"),
    ("process_state", "0", "SERVICE_BUSY"),
    ("speed_level", "0", "NEED_LOW"),
)
POLL_S = 1.0
FRESH_S = 1.6
VERIFY_S = 1.5


def inspect_service(client):
    state = {}
    error = None
    try:
        code = client.GetState(state)
    except Exception as exc:
        error = type(exc).__name__
        code = None
    if type(code) is not int:
        code = None
    fields = {k: str(state[k])[:48] if type(state.get(k)) in (str, int) else "" for k in FIELDS}
    blocked = []
    if code != 0:
        blocked.append("GET_STATE_ERROR")
    if not all(fields.values()):
        blocked.append("SERVICE_INCOMPLETE")
    for k, expected, mismatch in CHECKS:
        if fields[k] != expected:
            if k == "speed_level" and fields[k] != "1":
                mismatch = "UNKNOWN_SPEED"
            blocked.append(mismatch)
    return dict(code=code, **fields, ready=not blocked, blocked_by=blocked, error=error)


def stationary(c, now):
    return bool(
        c.client is not None
        and not c.fault
        and not c.pending
        and not c.active
        and c.verify is None
        and not c.need_stop
        and c.frame
        and 0 <= now - c.frame["t"] <= FRAME_MAX
        and check_state(c.feedback, now) == "OK"
        and quiet(c.feedback)
        and c.still is not None
        and now - c.still >= 0.45
    )


class Service:
    """The worker polls while idle and rechecks the service state during following."""

    def __init__(self, ctrl, meta, allow_low=False, clock=time.monotonic):
        self.c, self.meta, self.clock = ctrl, meta, clock
        self.allow_low = allow_low
        self.low_until = None
        self.failure = ""
        self.checked = self.clock()
        self.state = meta.get("service_initial")
        if not self.state:
            self.state = inspect_service(ctrl.client)
            meta["service_initial"] = self.state
        meta.update(low_requests=0, low_confirmed=0, service_last=self.state)

    def block(self):
        if self.failure:
            return self.failure
        if self.low_until is not None:
            return "VERIFY_LOW"
        if not 0 <= self.clock() - self.checked <= FRESH_S:
            return "SERVICE_STALE"
        return "" if self.state["ready"] else self.state["blocked_by"][0]

    def can_low(self):
        return (
            self.allow_low
            and self.block() == "NEED_LOW"
            and self.state["blocked_by"] == ["NEED_LOW"]
            and stationary(self.c, self.clock())
        )

    def refresh(self, source):
        previous = self.state
        self.state = inspect_service(self.c.client)
        self.checked = self.clock()
        self.meta["service_last"] = self.state
        if source != "poll" or previous != self.state:
            self.c.event("SERVICE", source=source, **self.state)
        if self.low_until is not None:
            if self.checked > self.low_until:
                self.failure = "LOW_NOT_VERIFIED"
                self.low_until = None
                self.c.event("REJECT", why=self.failure, state=self.state)
            elif self.state["ready"]:
                self.low_until = None
                self.meta["low_confirmed"] += 1
                self.c.still = None
                self.c.hits = 0
                self.c.event("LOW_CONFIRMED", speed_level="0")

    def poll(self):
        c = self.c
        if c.active or c.pending or c.need_stop or c.verify is not None or c.fault or self.failure:
            return
        if self.clock() - self.checked >= (0.18 if self.low_until is not None else POLL_S):
            self.refresh("poll")

    def select_low(self, msg, measure, finished, automatic=False):
        c = self.c

        def valid():
            return bool(
                not finished()
                and self.can_low()
                and (not automatic or (c.auto_enabled and c.auto_task is not None
                      and c.auto_task==c.frame.get("task") and c.accepts(c.frame)
                      and c.serial==0 and not c.brake_test and not self.meta["low_requests"]))
                and msg.get("seq") == c.frame["seq"]
                and number(msg.get("t"))
                and 0 <= self.clock() - msg["t"] < FRAME_MAX
            )

        if not valid():
            c.event("REJECT", why="LOW_NOT_READY")
            return
        self.refresh("before_low")
        measure()
        if not valid():
            c.event("REJECT", why="LOW_RECHECK_FAILED", state=self.state)
            return
        c.hits = 0
        c.still = None
        self.meta["low_requests"] += 1
        self.meta["auto_low_request44"]=automatic
        try:
            code = c.client.SpeedLevel(0)
        except Exception:
            code = None
        if type(code) is not int:
            code = None
        self.meta["low_rpc_code"] = code
        c.event("SET_LOW", code=code, requested=0, automatic=automatic)
        if code != 0:
            self.failure = "LOW_RPC_ERROR"
            c.event("REJECT", why=self.failure, code=code)
            return
        self.low_until = self.clock() + VERIFY_S
        self.refresh("after_low")
