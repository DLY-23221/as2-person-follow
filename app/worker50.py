"""Receive a bounded stream of geometry snapshots, never a motion client, image or key."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter, deque
import json, multiprocessing
from nav50 import Navigator


def init(gap, vmax):
    global nav
    nav = Navigator(gap, vmax)


def process(packet):
    r = json.loads(packet)
    return dict(nav.step(r), seq=r["seq"], task=r.get("task"), t=r["t_s"])


def freeze(r, p):
    x = {
        k: r.get(k)
        for k in (
            "seq",
            "task",
            "t_s",
            "target_id",
            "status",
            "state",
            "identity_check",
            "x_m",
            "y_m",
        )
    }
    x["identity"] = {
        "candidates": [
            {k: q.get(k) for k in ("id", "box")}
            for q in (r.get("identity") or {}).get("candidates", [])
        ]
    }
    d = r.get("path", {})
    x["path"] = {
        k: d[k]
        for k in ("map47", "registered", "strict32", "scan_ns", "odom30", "evidence19", "twist")
        if k in d
    }
    x["follow6"] = {"why": p["why"]}
    if "map17" in r:
        x["map17"] = r["map17"]
    return json.dumps(x, separators=(",", ":"), allow_nan=False)


class Worker:
    def __init__(self, out, gap, vmax):
        self.jobs = deque()
        self.last = None
        self.counts = Counter()
        self.log = (out / "nav50.jsonl").open("x", buffering=1)
        self.pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init,
            initargs=(gap, vmax),
        )

    def drain(self, all_jobs=False):
        while self.jobs and (all_jobs or self.jobs[0].done()):
            o = self.jobs.popleft().result()
            self.log.write(json.dumps(o, separators=(",", ":"), allow_nan=False) + "\n")
            self.last = o
            self.counts[o["mode"]] += 1

    def submit(self, r, p):
        self.drain()
        if len(self.jobs) < 3:
            self.jobs.append(self.pool.submit(process, freeze(r, p)))
        else:
            self.counts["SKIPPED_QUEUE"] += 1
        if (
            self.last
            and self.last["task"] == r["task"]
            and 0 <= r["t_s"] - self.last["t"] <= 0.35
        ):
            if p["why"] == "PROCESS_STALE":
                return dict(
                    seq=self.last["seq"],
                    mode="STALE / MAP ONLY",
                    edges=self.last.get("edges", []),
                    cmd=[0, 0, 0],
                    memory=True,
                )
            return self.last
        return None

    def close(self):
        try:
            self.drain(True)
        finally:
            self.pool.shutdown()
            self.log.close()
