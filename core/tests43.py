"""Exercise the production planner, visual lock and SDK guard on simulated sensors."""

import unittest

from drive6 import verified
from follow17 import Follow
from seek43 import SPAN, SPEED, Search, wrap
from tests17 import Guard, MockClient, Service, make_row, sample, settings, world


def grid(yaw=0.0, w=0.0, points=()):
    m = world(*points, twist=(0.0, 0.0, w))
    m.diag.update(odom30=[0.0, 0.0, yaw], strict32=True, evidence19={"status": "OK", "clusters": []})
    if points:
        import numpy as np
        from path6 import MID

        m.diag["evidence19"]["clusters"] = [
            {
                "cells": (np.argwhere(m.occupied) - MID).tolist(),
                "count": 10,
                "points": 120,
                "decision": "CONFIRMED",
                "sign": 1,
            }
        ]
    return m


def missing(i, tid=1, task=1, state="LOST", people=()):
    return {
        "task": task,
        "seq": i,
        "t_s": i * 0.1,
        "stamp_ns": i * 10**8,
        "gap_ms": 22.0,
        "state": state,
        "target_id": None,
        "identity_check": state,
        "status": "NO_TARGET",
        "track_ids": [c["id"] for c in people],
        "detector_count": len(people),
        "identity": {"prior_id": tid, "candidates": list(people)},
    }


class Seek43(unittest.TestCase):
    def setUp(self):
        self.cfg = settings()
        self.planner = Follow(self.cfg, 0.86)
        self.search = Search(self.cfg)

    def step(self, r, m=None):
        p = self.planner.step(r, grid() if m is None else m, search=self.search)
        self.search.remember(r, p)
        v = dict(p, t=r["t_s"] + 1)
        self.assertEqual(p["valid"], verified(v, None, True), str(p))
        return v

    def start(self, px=230, yaw=0, d=3.0):
        self.step(make_row(1, d=d, px=px))
        for i in range(2, 11):
            p = self.step(missing(i), grid(yaw))
            if i < 8:
                self.assertFalse(any(p["cmd"]))
        return p

    def test_left_right(self):
        for px, sign in [(420, 1), (-420, -1)]:
            p = self.start(px)
            self.assertEqual(p["cmd"], [0.0, 0.0, sign * SPEED])
            self.assertNotIn("distance", p)
            self.assertFalse(verified(p))
            self.assertFalse(verified(p, 0.2, True))

    def test_no_anchor_no_gear(self):
        self.assertFalse(self.step(missing(11))["valid"])
        # R6.44 preserves a close, still-approaching target. Only slow pivot allowed.
        self.assertEqual(self.start(d=1.3)["cmd"],[0.,0.,.07])
        self.assertFalse(self.start(d=0.96, px=0)["valid"])

    def test_reverses_once_and_waits(self):
        self.start(yaw=3.1)
        p = self.step(missing(11), grid(wrap(3.1 + SPAN + 0.001)))
        self.assertFalse(p["valid"])
        for i in range(12, 22):
            p = self.step(missing(i), grid(wrap(3.1 + SPAN + 0.008)))
        self.assertLess(p["cmd"][2], 0.0)
        self.assertFalse(self.step(missing(22), grid(3.1 - SPAN - 0.01))["valid"])
        self.assertFalse(self.step(missing(23), grid(3.1))["valid"])

    def test_wait_timeout_rearm(self):
        self.start()
        self.assertFalse(self.step(missing(245))["valid"])
        self.assertTrue(self.step(make_row(246))["valid"])

    def test_sweep_and_sensor_loss(self):
        self.start()
        for i, m, why in [
            (11, grid(points=[(0.33, 0.12)]), "TRAJECTORY_BLOCKED"),
            (12, grid(), "UNKNOWN_GROUND"),
        ]:
            if i == 12:
                m.floor[:] = False
            p = self.step(missing(i), m)
            self.assertEqual(p["why"], why)
            self.assertFalse(any(p["cmd"]))
        p = self.planner.step(missing(13), None, "NO_SCAN", self.search)
        self.assertFalse(p["valid"])
        self.assertFalse(self.step(missing(14))["valid"])

    def test_visual_clue(self):
        self.start()
        c = {"id": 1, "gate": "ELIGIBLE", "combined_cos": 0.31, "box": [200, 100, 300, 510]}
        for i in range(11, 26):
            r = missing(i, people=[c])
            self.assertFalse(self.step(r)["valid"])
            self.assertEqual(r["seek43"]["phase"], "REVIEW")
        for i in range(26, 36):
            p = self.step(missing(i, people=[dict(c, id=4)]))
        self.assertTrue(p["valid"])
        self.assertFalse(self.step(missing(36, people=[dict(c, id=4, combined_cos=0.6)]))["valid"])

    def test_malformed(self):
        p = self.start()
        for k, v in [
            ("cmd", [0.2, 0.0, SPEED]),
            ("cmd", [0.0, 0.0, 0.26]),
            ("cmd", [0.0, 0.0, -SPEED]),
            ("sweep17", "HOLD"),
            ("gap_ms", 51.0),
            ("distance", 3.0),
            ("track", None),
        ]:
            q = dict(p, **{k: v})
            q["checked"] = q["cmd"]
            self.assertFalse(verified(q, None, True))
        for k, v in [("offset", 2.0), ("age", 28.0), ("ref", 100), ("heading", float("nan"))]:
            q = dict(p, search43=dict(p["search43"], **{k: v}))
            self.assertFalse(verified(q, None, True))

    def test_cancel_replace(self):
        self.start()
        for i in range(11, 30):
            self.assertFalse(self.step(missing(i, task=2))["valid"])

    def test_real_reid_new_id(self):
        import tests40 as sim

        sim1 = sim.Direction40()
        sim1.setUp()
        sim1.lock.recent = sim.A.copy()
        r, _ = sim1.step(311, f=sim.A)
        self.assertTrue(self.step(r)["valid"])
        for i in range(312, 340):
            r, _ = sim1.step(i, tid=None, depth=False)
            p = self.step(r)
        self.assertEqual(p["route"], "SCAN_IN_PLACE")
        for i, expected in enumerate(("CONFIRM", "CONFIRM", "REBOUND", "TRACK"), 340):
            r, _ = sim1.step(i, tid=7, f=sim.A)
            self.assertEqual(r["state"], expected)
            p = self.step(r)
            self.assertEqual(bool(p["cmd"][0]), i == 343)
            self.assertNotIn("search43", p)

    def test_supervisor(self):
        cur = 1.0
        sdk = MockClient()
        log = []
        guard = Guard(sdk, log.append, lambda: cur, short_goal=0.86, auto_follow=True, auto_search=True)
        guard.service = Service(guard, {}, True, lambda: cur)
        yaw = 0.0
        for i in range(1, 71):
            cur = 1 + i * 0.1 + 0.03
            w = guard.last[2]
            yaw += 0.1 * w
            guard.state(dict(sample(cur, w=w), heading=yaw))
            if cur - guard.service.checked > 0.7:
                guard.service.refresh("follow")
            r = (
                make_row(i, px=90)
                if i <= 15
                else missing(i)
                if i <= 41
                else missing(i, state="CONFIRM")
                if i < 45
                else make_row(i, tid=8)
            )
            p = self.step(r, grid(yaw, w))
            guard.view(p)
            guard.auto_start(lambda: None, lambda: False)
            guard.tick()
            self.assertFalse(guard.fault, str(log[-4:]))
            self.assertEqual(guard.auto_task, 1, str(log[-4:]))
            if i == 15:
                self.assertGreater(guard.last[0], 0)
            if 16 <= i < 45:
                self.assertEqual(guard.last[:2], (0.0, 0.0))
            if i == 38:
                self.assertGreater(guard.last[2], 0, str(log[-5:]))
            if 42 <= i < 45:
                self.assertFalse(any(guard.last))
        self.assertEqual(guard.session, (1, 8))
        self.assertGreater(guard.last[0], 0)
        guard.stop("OPERATOR")
        self.assertIsNone(guard.auto_task)
        self.assertIsNone(guard.scan_ref)
        self.assertFalse(guard.need_stop)

    def test_late_search_after_stop(self):
        sdk = MockClient()
        g = Guard(sdk, lambda *_: None, lambda: 2.0, short_goal=0.86, auto_follow=True, auto_search=True)
        p = self.start()
        g.stop("OPERATOR")
        g.view(p)
        self.assertFalse(g.frame["valid"])
        self.assertIsNone(g.fault)
        self.assertIsNone(g.auto_task)
        self.assertFalse(sdk.commands)

    def test_sweeps_both_sides_with_feedback(self):
        for sign in (1, -1):
            self.run_scan(sign)

    def run_scan(self, sign):
        self.setUp()
        cur = 10.0
        sdk = MockClient()
        log = []
        guard = Guard(sdk, log.append, lambda: cur, short_goal=0.86, auto_follow=True, auto_search=True)
        guard.service = Service(guard, {}, True, lambda: cur)
        yaw = 0.0
        angles = []
        for i in range(1, 284):
            cur = 10 + i * 0.1 + 0.03
            w = guard.last[2]
            yaw += 0.1 * w
            guard.state(dict(sample(cur, w=w), heading=wrap(yaw)))
            if cur - guard.service.checked > 0.7:
                guard.service.refresh("follow")
            r = make_row(i, px=190 * sign) if i <= 15 else missing(i)
            p = self.step(r, grid(yaw, w))
            guard.view(dict(p, t=cur - 0.03))
            guard.auto_start(lambda: None, lambda: False)
            guard.tick()
            self.assertFalse(guard.fault, str(log[-2:]))
            self.assertEqual(guard.auto_task, 1, str(log[-2:]))
            if i > 15:
                if i == 16:
                    origin = yaw
                self.assertEqual(guard.last[:2], (0.0, 0.0))
                angles.append((yaw - origin) * sign)
        self.assertGreaterEqual(max(angles), SPAN)
        self.assertLessEqual(min(angles), -SPAN)
        self.assertLess(max(map(abs, angles)), SPAN + 0.04)
        self.assertFalse(any(guard.last))
        self.assertEqual(r["seek43"]["phase"], "WAIT_RETURN")
