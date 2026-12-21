"""Shared bounded retry logic for AS2 live following and read-only preview."""

from __future__ import annotations

import time
from concurrent.futures import Future
from types import SimpleNamespace

import cv2

from follow.selection import Lock, Qwen


TRANSIENT = frozenset(
    {
        "ReadTimeout",
        "ConnectTimeout",
        "Timeout",
        "ConnectionError",
        "ChunkedEncodingError",
        "HTTPError HTTP 408",
        "HTTPError HTTP 500",
        "HTTPError HTTP 502",
        "HTTPError HTTP 503",
        "HTTPError HTTP 504",
    }
)
PICK_STATES = frozenset({"API_ERROR", "RETRY_WAIT", "RESELECT", "AMBIGUOUS", "NO_MATCH"})
PICK_AGE = 0.30


def resize_query(frame, people):
    """Keep the full field of view. Never edit tracking boxes, masks, or embeddings."""
    h, w = frame.shape[:2]
    if w <= 1280 or any((p.box[3] - p.box[1]) * 1280 < 112 * w for p in people):
        return frame, people
    size = (1280, round(h * 1280 / w))
    scale = (size[0] / w, size[1] / h) * 2
    boxes = [
        SimpleNamespace(tid=p.tid, box=tuple(round(c * s) for c, s in zip(p.box, scale))) for p in people
    ]
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), boxes


class PreviewQwen(Qwen):
    def choose(self, command, frame, people):
        small, marked = resize_query(frame, people)
        return super().choose(command, small, marked)


class TrackingLock(Lock):
    """Continue visual search after loss. Never grant motion or reuse old depth."""

    def reset(self, command):
        super().reset(command)
        self.link40 = None
        self._last_update28 = None

    def _follow(self, people, t):
        previous = getattr(self, "_last_update28", None)
        self._last_update28 = t
        # Consume this frame's evidence once. Never use a prior frame to
        # authorize continuity after a miss, new task or genuine ID change.
        link, self.link40 = self.link40, None
        if (link and link.get("return46") and link.get("track")==self.tid
                and self.status in ("LOST","CONFIRM")):
            same=[p for p in people if p.tid==self.tid and p.mask is not None]
            if len(same)==1:
                self.score=None
                link["restored46"]=True
                return self._accept(same[0],t,"REBOUND")
        if (link and link.get("return41") and link.get("track")==self.tid
                and self.status=="LOST" and .08 <= t-self.last_seen <= .22):
            same = [p for p in people if p.tid==self.tid and p.mask is not None]
            if len(same)==1:
                # REBOUND is non-moving. Require another current measurement
                # with valid scene review and range for any motion.
                link["restored41"] = True
                return self._accept(same[0],t,"REBOUND")
        if (link and link.get("continuation") and link.get("track")==self.tid
                and self.status in ("LOCKED","TRACK","REBOUND")
                and .04 <= t-self.last_seen <= .165):
            same = [p for p in people if p.tid == self.tid and p.mask is not None]
            if len(same)==1:
                p = same[0]
                self.score = float(.45*(p.feat @ self.anchor)+.55*(p.feat @ self.recent))
                link["used"]=True
                return self._accept(p,t,"TRACK")
        if link and (link.get("iou")==0 or (link.get("reason")=="DISCONTINUITY"
                        and t-self.last_seen > .22)):
            # A reused ID at an unrelated position cannot establish continuity.
            self.hits, self.candidate, self.status = 0, None, "LOST"
        if t - self.last_seen <= self.cfg["lost_s"]:
            return super()._follow(people, t)
        # Always use R1 recovery matching, including different tracker IDs.
        # Never let a returning ID use the less strict uninterrupted track path.
        if self.status != "CONFIRM" or previous is None or t - previous > self.cfg["lost_s"]:
            self.hits, self.candidate = 0, None
            self.status = "LOST"
        original = self.cfg
        self.cfg = dict(original, lost_s=float("inf"))
        try:
            return super()._follow(people, t)
        finally:
            self.cfg = original


class PreviewLock(TrackingLock):
    """R1 still checks the reply, current ID, ReID, competing IDs and freshness."""

    def __init__(self, cfg, command, client=None):
        target = dict(cfg["target"])
        target["max_queries"] = max(1, min(3, int(target["max_queries"])))
        # No benefit in waiting for an idle socket beyond the accepted age of a selection.
        q = dict(cfg["qwen"])
        q["timeout_s"] = min(float(q["timeout_s"]), float(target["query_fresh_s"]))
        self.read_s = q["timeout_s"]
        super().__init__(
            dict(cfg, target=target),
            "qwen",
            command,
            live=True,
            client=client if client is not None else PreviewQwen(q),
        )

    def reset(self, command):
        super().reset(command)
        self.next_try = None
        self.started = None
        self.event = None
        self.manual = False
        self.manual_seq = None

    def use_pick(self, saved, seq, capture_t):
        """Submit an explicit operator choice to the *same* snapshot validation path.

        A ready future is a local decision, not an API request. It cannot contact
        the service. Failure leaves RESELECT until the operator chooses again.
        """
        self.reset(self.command)
        self.manual = True
        self.manual_seq = int(seq)
        choice = Future()
        choice.set_result(("select", saved.tid))
        self.pending = (choice, {saved.tid: saved}, capture_t)
        self.status = "PICK_CHECK"

    def _manual_step(self, frame, people, t):
        if self.pending:
            _, snap, before = self.pending
            tid = next(iter(snap))
            if (
                not 0 < t - before <= PICK_AGE
                or not 0 <= time.monotonic() - before <= PICK_AGE
                or not any(p.tid == tid and p.mask is not None for p in people)
            ):
                self.status, self.pending = "RESELECT", None
                return None
        # No fall-through to an automatic query on a manual task.
        if self.anchor is None and self.pending is None:
            return None
        return super().step(frame, people, t)

    def step(self, frame, people, t):
        self.event = None
        if self.manual:
            return self._manual_step(frame, people, t)
        if self.next_try is not None:
            if t < self.next_try:
                return None
            self.status, self.error, self.next_try = "WAIT", None, None
        old = self.pending
        calls = self.calls
        now = time.monotonic()
        person = super().step(frame, people, t)
        if self.calls != calls:
            self.started = now
            self.event = dict(result="SENT", attempt=self.queries)
        if self.pending is not None or self.started is None:
            return person
        # Exactly once per completed request, including immediate worker failures.
        elapsed = time.monotonic() - self.started
        self.started = None
        expired = self.status == "RESELECT" and old is not None and now - old[2] > self.cfg["query_fresh_s"]
        reason = "STALE_REPLY" if expired else (self.error or self.status)
        if self.status == "WAIT":
            reason = "NONE"
            if self.queries >= self.cfg["max_queries"]:
                self.status = "NO_MATCH"
        self.event = dict(result=reason, attempt=self.queries, observed_ms=round(1000 * elapsed, 1))
        if (expired or self.error in TRANSIENT) and self.queries < self.cfg["max_queries"]:
            delay = max(float(self.cfg["retry_s"]), float(self.queries))
            self.next_try = t + delay
            self.event["retry_after_s"] = delay
            self.status = "RETRY_WAIT"
        return person

    def report(self, t):
        data = dict(
            attempt=self.queries,
            limit=self.cfg["max_queries"],
            read_timeout_s=self.read_s,
            fresh_s=self.cfg["query_fresh_s"],
            manual_available=self.status in PICK_STATES,
        )
        if self.event is not None:
            data["event"] = self.event
        if self.manual:
            data["picked_from_seq"] = self.manual_seq
        if self.next_try is not None:
            data["retry_in_s"] = round(max(0, self.next_try - t), 2)
        return data


class AutoLock(PreviewLock):
    """Use the same retries, but never permit manual picks on the live path."""
    def __init__(self, cfg, command, client=None):
        # Keep original image resolution for the production query.
        q = dict(cfg["qwen"])
        q["timeout_s"] = min(float(q["timeout_s"]), float(cfg["target"]["query_fresh_s"]))
        super().__init__(cfg, command, client if client is not None else Qwen(q))

    def use_pick(self, *args):
        raise ValueError("禁止在实机任务中手动指定检测编号")

    def report(self, t):
        return dict(super().report(t), manual_available=False)


def notice(row):
    stats = row.get("selection67", {})
    event = stats.get("event")
    if not event:
        return
    head = f"Qwen {event['attempt']}/{stats['limit']}"
    if event["result"] == "SENT":
        ids = [c["id"] for c in row["identity"]["candidates"] if c["gate"] == "ELIGIBLE"]
        print(f"{head} 已提交选人，候选 {ids}", flush=True)
        return
    tail = ""
    if "retry_after_s" in event:
        tail = f"。{event['retry_after_s']:g} 秒后有候选时用新画面重试"
    elif stats["manual_available"]:
        tail = "。核对画面后按对应数字键选框，或按 R 重新请求"
    print(f"{head} {event['result']}，约 {event['observed_ms'] / 1000:.2f} 秒{tail}", flush=True)
