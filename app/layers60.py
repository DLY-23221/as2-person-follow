"""Read-only overlays for the HUD, recorded routes and offline replay."""

import numpy as np
from collections import deque
import base64
import json
import math
import cv2


def cells(r):
    d = r.get("path") or {}
    m = d.get("map47") or {}
    g = r.get("map17") or {}
    old = r.get("place57") or {}
    history = m.get("rear", [])
    if "history63" in r:
        from path6 import MID, N
        bits = np.frombuffer(base64.b64decode(r["history63"], validate=True), dtype=np.uint8)
        if len(bits) != (N * N + 7) // 8:
            raise ValueError("invalid ground layer")
        history = np.argwhere(np.unpackbits(bits, count=N*N).reshape(N, N)) - MID
    if (
        not m
        or not d.get("registered")
        or m.get("reset")
        or old.get("epoch") != m.get("epoch")
    ):
        old = {}
    return [
        old.get("floor", []),
        old.get("walls", []),
        g.get("floor50", g.get("floor", [])),
        history,
        g.get("occ", []),
        list(g.get("weak", [])) + list(g.get("drops", [])),
    ]


def pack(v):
    if not len(v):
        return ""
    a = np.asarray(v, dtype=int).reshape(-1, 2)
    a = a + np.array([32, 64])
    a = a[((a >= 0) & (a < [112, 128])).all(1)]
    bits = np.zeros((112, 128), np.uint8)
    bits[tuple(a.T)] = 1
    return base64.b64encode(np.packbits(bits).tobytes()).decode()


class DisplayMap:
    """One immutable display snapshot. Never attach its layers to a plan."""
    def __init__(self):
        self.last = None

    def update(self, row):
        if self.last and self.last["task"] != row["task"]:
            self.last = None
        d = row.get("path", {})
        if d.get("status") == "SELF_REF_UNCERTAIN":
            return self.last
        if d.get("registered") and d.get("map47") and row.get("map17"):
            self.last = {k: row[k] for k in ("seq", "task", "t_s", "map17", "history63",
                                              "place57", "walk60") if k in row}
            self.last["path"] = dict(registered=True, map47=d["map47"])
            self.last["edges"] = row["nav50"].get("edges", [])
        return None


class Trace:
    def __init__(self):
        self.path = deque(maxlen=900)
        self.ep = None

    def project(self, r):
        d = r.get("path") or {}
        if d.get("pose_only63"):
            # Check the epoch on the next real observation.
            return []
        m = d.get("map47") or {}
        if m.get("epoch") != self.ep or m.get("reset"):
            self.path.clear()
            self.ep = m.get("epoch")
        if self.ep is None or not d.get("registered") or d.get("odom30") is None:
            return []
        x, y, h = d["odom30"]
        if not self.path or math.dist(self.path[-1], (x, y)) > 0.015:
            self.path.append((x, y))
        c, s = math.cos(h), math.sin(h)
        return (
            ((np.asarray(self.path) - [x, y]) @ np.array([[c, -s], [s, c]]))
            .round(3)
            .tolist()
        )

    def attach(self, o, r):
        o["walk60"] = self.project(r)
        o["fusion60"] = (
            r.get("usage57") if o.get("mode") != "STALE_OR_MISSING" else None
        )
        o["layers60"] = [pack(v) for v in cells(r)]
        o["site60"] = r.get("site47", "NO_MAP")
        o["match60"] = r.get("match60")
        o["edge60"] = r.get("edge60")
        o["sdk60"] = (r.get("as2_feedback") or {}).get("why")
        o["actual60"] = (r.get("nav50") or {}).get("planner_mode56")


def hud60(panel, r, proj):
    colors = [
        (70, 58, 54),
        (171, 123, 146),
        (84, 94, 23),
        (187, 96, 43),
        (54, 81, 230),
        (25, 174, 244),
    ]
    data = cells(r)
    for j in (0, 1, 3, 2, 4, 5):
        layer, color = data[j], colors[j]
        if not len(layer):
            continue
        q = proj(np.asarray(layer) * 0.05)
        q = q[(q[:, 0] > 0) & (q[:, 0] < 333) & (q[:, 1] > 0) & (q[:, 1] < 333)]
        x, y = q.T
        for dy in (-1, 0, 1):
            panel[y + dy, x - 1] = panel[y + dy, x] = panel[y + dy, x + 1] = color
    if r.get("walk60"):
        cv2.polylines(panel, [proj(r["walk60"])], False, (250, 249, 244), 2)


def finish60(folder):
    from run50 import render

    trace = Trace()
    out = folder / "report"
    sent = {}
    if (out / "drive_events.jsonl").exists():
        with (out / "drive_events.jsonl").open() as f:
            for e in map(json.loads, f):
                if e.get("event") == "MOVE":
                    sent[e["seq"]] = e["cmd"]
    rows = []
    with (out / "trace.jsonl").open() as f:
        for r in map(json.loads, f):
            o = dict(r["nav50"])
            trace.attach(o, r)
            o["sent"] = sent.get(r["seq"])
            rows.append(o)
    if rows:
        render(folder, {"R6.63 · 本次实录": rows})
        print("本机地图回放", folder / "routes.html", flush=True)
