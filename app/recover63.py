"""Async clothing comparison for auto-search. No command or sensor access."""

import time
import cv2
import numpy as np

from follow.selection import dispatch
from identity43 import overlap
from visual53 import separate
from scene55 import box_ok


def crop(frame, person):
    x, y, u, v = map(int, person.box)
    mask = person.mask[y:v, x:u]
    if not mask.size or not mask.any():
        return None
    patch = cv2.bitwise_and(frame[y:v, x:u], frame[y:v, x:u], mask=mask.astype(np.uint8))
    scale = min(1., 512. / max(patch.shape[:2]))
    if scale < 1.:
        patch = cv2.resize(patch, (max(1, round((u-x)*scale)), max(1, round((v-y)*scale))))
    return patch


class Recovery63:
    def __init__(self):
        self.owner = self.reference = self.reference_t = None
        self.clear_loss()

    def clear_loss(self):
        self.discard()
        self.reviewed = set()
        self.sent = -float("inf")
        self.attempts = 0

    def discard(self):
        self.pending = None
        self.streaks = {}
        self.snapshots = {}

    def remember(self, row, frame, person, t):
        self.clear_loss()
        key = row["task"], person.tid
        if self.owner == key and 0 <= t - self.reference_t < .8:
            return
        patch = crop(frame, person)
        if patch is not None:
            self.owner, self.reference, self.reference_t = key, patch, t

    def select(self, row, frame, people, lock, t):
        """A reply can nominate only the same continuously visible candidate."""
        if (self.owner != (row["task"], lock.tid) or not lock.command
                or lock.last_seen is None or t - lock.last_seen < .5
                or not row.get("fresh_reid63") or lock.pending is not None):
            return
        seq = row["seq"]
        items = row["identity"]["candidates"]
        eligible = {p["id"] for p in items if p["gate"] == "ELIGIBLE"}
        active = {}
        if len(people) == row["detector_count"] == len({p.tid for p in people}):
            for p in people:
                b = list(map(int, p.box))
                if (p.tid in eligible and p.tid > 0 and box_ok(b) and b[3]-b[1] >= 105
                        and b[0] >= 3 and b[2] <= frame.shape[1]-3
                        and separate(row, p.tid, b) and np.isfinite(p.feat).all()):
                    active[p.tid] = p
        old, self.streaks = self.streaks, {}
        for tid, p in active.items():
            prev = old.get(tid)
            linked = (prev and prev[0]+1 == seq and .04 <= t-prev[1] <= .165
                      and overlap(prev[2], p.box) >= .35)
            self.streaks[tid] = (seq, t, p.box, prev[3]+1 if linked else 1)
            if not linked:
                self.snapshots.pop(tid, None)

        # Track the same visible box through oscillations around the threshold.
        # A local confirmation sequence gets first chance to finish.
        if row["state"] == "CONFIRM":
            return
        if self.pending is not None:
            self.snapshots = {k:v for k,v in self.snapshots.items() if k in active}
            age = max(t-self.sent, time.monotonic()-self.started)
            note = row["qwen_recover63"] = dict(result="PENDING", attempt=self.attempts,
                                                age_ms=round(1000*age), source=self.source)
            if not self.pending.done():
                if age > lock.cfg["query_fresh_s"]:
                    note["result"] = "EXPIRED"
                return
            job, self.pending = self.pending, None
            if not 0 < age <= lock.cfg["query_fresh_s"]:
                note["result"] = "STALE_REPLY"
                return
            try:
                status, tid = job.result()
            except Exception as exc:
                note.update(result="API_ERROR", error=type(exc).__name__)
                return
            self.reviewed.add(self.request_ids)
            if status != "select":
                note["result"] = "NONE" if status == "none" else "AMBIGUOUS"
                return
            if type(tid) is not int or tid not in self.snapshots:
                note["result"] = "CANDIDATE_CHANGED"
                return
            # Compare with the candidate at request time, not the old target pose.
            p, feature = active[tid], self.snapshots[tid]
            score = float(p.feat @ feature)
            note.update(candidate=tid, snapshot_cos=round(score, 4))
            if (not np.isfinite(score) or score < lock.cfg["same_id_min_cos"]
                    or any(not float(q.feat @ feature) <= score-lock.cfg["recover_margin"]
                           for q in people if q.tid != tid)):
                note["result"] = "SNAPSHOT_CONFLICT"
                return
            # Keep the finished future only while the selected track is still
            # continuous and the reply is fresh. Never reuse an old depth.
            self.pending = job
            note["result"] = "DEPTH_RECHECK"
            return p

        ids = tuple(sorted(active))
        if (not ids or ids in self.reviewed or len(ids) > 6
                or self.attempts >= lock.cfg["max_queries"] or t-self.sent < lock.cfg["retry_s"]
                or any(self.streaks[k][3] < lock.cfg["recover_frames"] for k in ids)):
            return
        images = {k:crop(frame, active[k]) for k in ids}
        if any(a is None for a in images.values()):
            return
        self.request_ids = ids
        self.snapshots = {k:active[k].feat.copy() for k in ids}
        self.sent, self.started, self.source = t, time.monotonic(), seq
        self.attempts += 1
        lock.calls += 1
        command, reference, client = lock.command, self.reference, lock.client
        self.pending = dispatch(lambda: client.recover(command, reference, images), True)
        row["qwen_requests"] = lock.calls
        row["qwen_recover63"] = dict(result="SENT", attempt=self.attempts, source=seq, ids=list(ids))
