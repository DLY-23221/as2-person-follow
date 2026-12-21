"""Regression: pivoting never grants permission to reverse."""

import sys, unittest
from pathlib import Path
from unittest.mock import patch

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base.parent / "core"), str(base.parent)]
import numpy as np
import maps57, tests58
from grid50 import Scene, N, rot
from pivot61 import check, Reorient
from map47 import Snapshot, field
from tests17 import MID, make_row
from drive56 import verified


def scene(yaw=0.0):
    return Scene(np.zeros((N, N), bool), np.ones((N, N), bool), yaw=yaw)


class Checks61(unittest.TestCase):
    def test_corners(self):
        s = scene(0.767)
        s.hits = np.array([[0.339, -0.254], [0.41, -0.253]]) @ rot(s.yaw).T
        self.assertEqual(check(s, 0.179, {}), "CLEAR")
        self.assertEqual(check(s, -0.179, {}), "OCCUPIED")
        s.hits = -s.hits
        self.assertEqual(check(s, -0.179, {}), "OCCUPIED")
        s.hits = np.array([[0.34, -0.242]]) @ rot(s.yaw).T
        self.assertEqual(check(s, 0.18, {}), "OCCUPIED")
        self.assertEqual(check(s, -0.18, {}), "OCCUPIED")

    def test_terrain(self):
        s = scene()
        s.unknown = np.array([[-0.36, -0.241]])
        self.assertEqual(check(s, 0.2, {}), "CLEAR")
        s.rear_support57 = s.unknown.copy()
        self.assertEqual(check(s, 0.2, {}), "CLEAR")
        self.assertEqual(check(s, 0.2, dict(weak=[[-7, -5]])), "LIVE_WEAK")
        self.assertEqual(check(s, 0.2, dict(occ=[[-7, -5]])), "LIVE_OCC")

    def test_after_wait(self):
        h = tests58.Checks58()
        h.setUp()
        h.warm()
        for _ in range(145):
            h.feed(obs=True)
        self.assertEqual(h.r["rear58"]["reason"], "REAR_RETURN")
        fn = maps57.integrate

        def wall(s, r):
            fn(s, r)
            s.hits = np.array([[0.32, -0.241]]) @ rot(s.yaw).T

        def target(r, g):
            r.update(make_row(r["seq"], d=2.55, px=88))
            floor = np.zeros_like(g.floor)
            floor[MID - 13 : MID + 1, MID - 9 : MID + 10] = True
            g.rear37 = (Snapshot(field(floor), r["t_s"]), None, None, r["t_s"])

        with patch.object(maps57, "integrate", wall):
            for _ in range(13):
                p = h.feed(run=True, blocked=False, mut=target)
                self.assertNotIn("rear_confirm60", h.r)
                self.assertNotIn("rear58", h.r)
                self.assertEqual(p["why"], "NAV_PIVOT", str(h.r.get("sweep17"))[:320])
                self.assertTrue(verified(p))
                self.assertEqual(p["cmd"][:2], [0.0, 0.0])
                self.assertGreater(p["cmd"][2], 0.0)
            self.assertTrue(any(c[2] > 0 for c in h.h.client.commands))
            self.assertFalse(any(c[0] for c in h.h.client.commands))
            p = h.feed(run=True, blocked=False, mut=target, obs=True)
            self.assertFalse(p["valid"])
            self.assertEqual(h.r["nav50"]["turn61"]["reason"], "REAR_SCAN")
            self.assertGreater(h.h.client.stops, 0)

    def test_identity_scan_fallback(self):
        h = tests58.Checks58()
        h.setUp()
        h.warm()

        def amb(r, g):
            r["identity_check"] = "TARGET_OVERLAP"
            r["aim44"] = dict(
                source="TORSO", clipped=False, u=1430.5, v=367.0, ray_deg=-38.4
            )

        p = None
        for _ in range(20):
            p = h.feed(run=True, blocked=False, mut=amb)
            if p["why"] == "IDENTITY_SCAN":
                break
            self.assertEqual(p["why"], "IDENTITY_REVIEW", p)
            self.assertFalse(any(p["cmd"]))
        self.assertEqual(p["why"], "IDENTITY_SCAN", p)
        self.assertEqual(p["cmd"][:2], [0.0, 0.0])
        self.assertLess(p["cmd"][2], 0.0)
        self.assertTrue(verified(p, auto_search=True))

    def test_budget(self):
        s = scene()
        r, g = tests58.row(1, blocked=False)

        def propose():
            o = dict(mode="START_OVERLAP", person=[2.0, 0.55])
            a.consider(r, s, o, p, (1, 1, 1), 0.86)
            return o

        a = Reorient()
        p = np.zeros(3)
        self.assertEqual(propose()["mode"], "PIVOT")
        r["t_s"] += 14
        self.assertEqual(propose()["mode"], "PIVOT")
        p[2] = 0.25
        self.assertEqual(propose()["turn61"]["reason"], "REPLAN")
        p[2] = 0
        r["applied_turn61"] = 0.1
        self.assertEqual(propose()["mode"], "PIVOT")
        r["t_s"] += 4.1
        self.assertEqual(propose()["turn61"]["reason"], "REPLAN")
        r["state"] = "LOST"
        self.assertNotIn("turn61", propose())

    def test_reanchor_after_pivot_timeout(self):
        s = scene()
        r, g = tests58.row(1, blocked=False)

        def propose():
            o = dict(mode="START_OVERLAP", person=[2.0, 0.55])
            a.consider(r, s, o, p, (1, 1, 1), 0.86)
            return o

        a = Reorient()
        p = np.zeros(3)
        self.assertEqual(propose()["mode"], "PIVOT")
        r["applied_turn61"] = 0.1
        propose()
        r["t_s"] += 4.1
        self.assertEqual(propose()["turn61"]["reason"], "REPLAN")
        self.assertEqual(propose()["mode"], "PIVOT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
