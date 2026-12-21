"""Offline checks. No calls to robot hardware or to Qwen."""

from __future__ import annotations
import math
import time
from types import SimpleNamespace
import numpy as np
from depth43 import ROT, TL
from follow.vision import Person
from person6 import Target
from vision45 import observe


def geometry(*blocks, flat=True):
    x, y = np.meshgrid(np.arange(-0.65, 2.6, 0.045), np.arange(-1.95, 1.95, 0.045))
    pts = [np.column_stack([x.ravel(), y.ravel(), np.full(x.size, -0.36)])] if flat else []
    for ax, bx, ay, by in blocks:
        x, y, z = np.meshgrid(np.arange(ax, bx, 0.04), np.arange(ay, by, 0.04), np.linspace(-0.24, 0.30, 8))
        pts.append(np.column_stack((x.ravel(), y.ravel(), z.ravel())))
    base = np.concatenate(pts)
    return (base - TL) @ ROT["CAD_Z90"]


def make_row(seq=1, d=3.0, px=0, tid=1):
    angle = math.atan2(21.382 + px, 540)
    return dict(
        seq=seq,
        t_s=seq * 0.1,
        task=1,
        stamp_ns=seq * 10**8,
        gap_ms=24.0,
        state="TRACK",
        target_id=tid,
        box=[896 - px, 120, 1024 - px, 530],
        conf=0.90,
        identity=dict(prior_id=tid, reason="ACCEPTED"),
        track_ids=[tid],
        identity_check="SINGLE",
        detector_count=1,
        status="OK",
        support=60,
        range_m=d,
        bearing_deg=math.degrees(angle),
        xy_disagreement_m=0.02,
        x_m=d * math.cos(angle),
        y_m=d * math.sin(angle),
    )


class MockClient:
    def __init__(self):
        self.commands = []
        self.stops = 0
        self.level = 0
        self.code = 0

    def GetState(self, state):
        state.update(fsm_id="3", process_state="0", fsm_name="NORMAL_WALK", speed_level=self.level)
        return 0

    def Move(self, *vel):
        self.commands.append(vel)
        return self.code

    def SpeedLevel(self, level):
        self.level = level
        return 0

    def StopMove(self):
        self.stops += 1
        return 0


def check_identity(cfg):
    class Query:
        def choose(self, command, frame, people):
            assert "灰色" in command
            return "select", 2

    lock = Target(cfg, "跟随穿灰色上衣的女生", client=Query())
    image = np.zeros((1080, 1920, 3), np.uint8)

    def make(tid, x, feat):
        mask = np.zeros(image.shape[:2], bool)
        mask[100:640, x : x + 145] = True
        return Person(tid, (x, 100, x + 145, 640), 0.83, np.array(feat, dtype=np.float32), mask)

    people = [make(1, 220, [1, 0]), make(2, 880, [0, 1])]

    def step(n):
        features = np.stack([p.feat for p in people])
        raw = observe(
            [p.box for p in people], [p.confidence for p in people], features, [p.mask for p in people]
        )
        for det, p in zip(raw["raw"], people):
            det["track_id"] = p.tid
        v = SimpleNamespace(n_detected=2, overlap_review=raw, scene_features=features)
        r = {}
        lock.update(r, image, v, people, None, n * 0.10)
        return r

    for n in range(1, 14):
        r = step(n)
        if r["state"] == "TRACK":
            break
        time.sleep(0.005)
    assert r["target_id"] == 2 and r["identity_check"] == "DISTINCT", r
    people[0] = make(1, 860, [1, 0])
    assert step(n + 1)["identity_check"] == "TARGET_OVERLAP"
    people[0] = make(1, 220, [0, 1])
    assert step(n + 2)["identity_check"] == "REID_AMBIGUOUS"
    lock.clear("")
    assert step(n + 3)["state"] == "PAUSED" and lock.lock.calls == 1
