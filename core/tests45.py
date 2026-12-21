"""Regression coverage for the R6.44 field report. Simulated SDK only."""

import json
import unittest
from unittest.mock import Mock, patch
import numpy as np
import tests29
from tests17 import make_row, world, settings
from follow17 import Follow, Perception, SelfReferenceFailure, LIMIT
from core16 import reference_stats
from path6 import MID
from rear45 import review
from field23 import cue


class Intent(unittest.TestCase):
    send = tests29.Session29.send

    def setUp(self):
        tests29.Session29.setUp(self)
        self.send(12)
        self.assertTrue(self.g.need_stop)

    def idle_late(self):
        self.t+=.1
        self.seq+=1
        self.g.state(tests29.sample(self.t))
        # Capture gap like the recorded 1279 -> 1280, then a 293 ms latency.
        pkt=dict(self.g.frame,seq=self.seq,stamp=self.g.frame["stamp"]+1,
                 t=self.t-.293,why="PROCESS_STALE",cmd=[0.,0.,0.],valid=False,track=None)
        self.g.view(pkt)
        self.g.auto_start(lambda:None,lambda:False)
        self.g.tick()

    def test_idle_timeout_after_lost(self):
        self.send(10,reason="LOST",tid=None)
        self.assertFalse(self.g.active)
        n=len(self.client.commands)
        for _ in range(3):
            self.send(3,reason="LOST",tid=None)
            for _ in range(2):
                self.t+=.1
                self.g.state(tests29.sample(self.t))
            self.idle_late()
            self.assertEqual(self.g.auto_task,1)
            self.assertEqual(self.g.hits,0)
        self.send(3,reason="LOST",tid=None)
        self.send(1,reason="REBOUND",tid=1)
        self.send(2)
        self.assertEqual(len(self.client.commands),n)
        self.send(6)
        self.assertTrue(self.g.active)
        self.assertTrue(any(e["event"]=="IDLE_FRAME_EXPIRED" for e in self.log))

    def test_idle_timeout_not_rearm(self):
        self.send(10,reason="LOST",tid=None)
        n=len(self.client.commands)
        self.g.stop("OPERATOR")
        for _ in range(2):
            self.t+=.1
            self.g.state(tests29.sample(self.t))
        self.idle_late()
        self.send(14)
        self.assertIsNone(self.g.auto_task)
        self.assertEqual(len(self.client.commands),n)

    def test_failure_burst(self):
        base = len(self.client.commands)
        self.send(1, "SELF_REF_UNCERTAIN")
        self.assertEqual(self.client.stops, 1)
        self.assertIsNone(self.g.session)
        self.assertEqual(self.g.last, (0.0, 0.0, 0.0))
        self.send(1, "UNKNOWN_GROUND")
        self.send(2)
        self.send(12, "SELF_REF_UNCERTAIN")
        self.send(2)
        self.assertEqual(self.g.auto_task, 1)
        self.assertEqual(len(self.client.commands), base)
        self.send(7)
        self.assertTrue(self.g.active)
        self.assertGreater(len(self.client.commands), base)
        self.assertEqual(self.g.session, (1, 1))
        self.assertFalse(any(e["event"] == "AUTO_CANCEL" for e in self.log))

    def test_data_waits_and_restarts(self):
        for why in (
            "NO_DYNAMIC_FLOOR",
            "WAIT_STATE_SYNC",
            "PLANE_IMU_DISAGREE",
            "EMPTY_SCAN",
            "EMPTY_ENVIRONMENT",
            "UNPAIRED",
            "NO_RANGE",
            "WAIT_STILL_REF",
            "NO_SCAN",
        ):
            self.send(1, why)
            self.assertFalse(self.g.need_stop, why)
            base = len(self.client.commands)
            self.send(3, why)
            self.assertEqual(len(self.client.commands), base)
            self.assertEqual(self.g.auto_task, 1, why)
            self.send(12)
            self.assertGreater(len(self.client.commands), base, why)

    def test_ground_without_fast_resume(self):
        # A failed fast-pause eligibility check must fall back to a new session.
        self.send(1, "UNKNOWN_GROUND")
        self.assertFalse(self.g.active)
        self.assertEqual(self.g.auto_task, 1)
        self.assertIsNotNone(self.g.wait34)
        self.send(12)
        self.assertTrue(self.g.need_stop)

    def test_interrupted_start(self):
        for why in ("START_TIMEOUT", "START_INTERRUPTED", "RECOVERY_TIMEOUT", "SERVICE_STALE"):
            self.g.stop(why)
            self.assertIsNotNone(self.g.wait34)
            self.send(12)
            self.assertTrue(self.g.active, why)

    def test_rebound_after_loss(self):
        self.send(1, "SELF_REF_UNCERTAIN")
        n = len(self.client.commands)
        self.send(12, tid=9)
        self.assertEqual(len(self.client.commands), n)
        self.send(1, "REBOUND", tid=9)
        self.send(2, tid=9)
        self.assertEqual(len(self.client.commands), n)
        self.send(10, tid=9)
        self.assertEqual(self.g.session, (1, 9))
        self.assertGreater(len(self.client.commands), n)

    def test_same_id_after_false_switch(self):
        self.send(9, tid=8)
        self.assertFalse(self.g.need_stop)
        self.assertEqual(self.g.wait34[0], (1, 1))
        self.send(10, tid=1)
        self.assertTrue(self.g.need_stop)
        self.assertEqual(self.g.session, (1, 1))

    def test_operator_and_fault_win(self):
        for cause in (
            "OPERATOR",
            "HOST_LINK_LOST",
            "SESSION_END",
            "NEED_MODE_3",
            "SERVICE_MODE",
            "NEED_LOW",
            "BAD_STATE",
            "FEEDBACK_LIMIT",
        ):
            self.setUp()
            self.send(1, "SELF_REF_UNCERTAIN")
            n = len(self.client.commands)
            self.g.stop(cause)
            self.send(1, "REBOUND", tid=3)
            self.send(15, tid=3)
            self.assertIsNone(self.g.auto_task)
            self.assertEqual(self.g.off45, cause)
            self.assertEqual(len(self.client.commands), n)
            self.assertTrue(any(e["event"] == "AUTO_CANCEL" and e["why"] == cause for e in self.log))

    def test_failed_stop_latched(self):
        self.client.StopMove = lambda: 3104
        self.send(1, "SELF_REF_UNCERTAIN")
        self.assertIsNone(self.g.auto_task)
        self.assertEqual(self.g.fault, "STOP_NOT_ACKNOWLEDGED")
        self.g.new_task(2)
        self.send(11, task=2)
        self.assertFalse(self.g.active)


class Ref(unittest.TestCase):
    def test_boundary(self):
        self.assertTrue(reference_stats(120, 0.80)["registered"])
        self.assertEqual(reference_stats(119, 0.9)["anchor_failed45"], ["POINT_COUNT"])
        self.assertEqual(reference_stats(25001, 20000 / 25001)["anchor_failed45"], ["MATCH_RATIO"])
        self.assertEqual(reference_stats(0, 0)["anchor_failed45"], ["POINT_COUNT", "MATCH_RATIO"])

    def test_error_metadata(self):
        d = reference_stats(2500, 0.79)
        sensor = Perception.__new__(Perception)
        sensor.anchor = 1
        sensor.states = Mock()
        sensor.states.sample.return_value = (None, {})
        sensor.bank = sensor.fixed = None
        sensor.filter_legs = False
        ready = (315, 45, None, None, {}, None, 5, (None, {}))
        with patch("follow17.process", return_value=(None, None, None, None, d, None)):
            with self.assertRaises(SelfReferenceFailure) as exc:
                sensor.frame(None, 45, 1.0, [], seq=315, ready=ready)
        note = json.loads(json.dumps(exc.exception.reference45, allow_nan=False))
        self.assertEqual(note["anchor_n"], 2500)
        self.assertEqual(note["anchor_matched"], 1975)
        self.assertEqual(note["anchor_match"], 0.79)
        self.assertFalse(note["registered"])
        title, msg = cue(
            dict(path=note, follow6=dict(why="SELF_REF_UNCERTAIN")), dict(waiting35=True, auto_task=1)
        )
        self.assertIn("SELF", title)
        self.assertIn("79.00%", msg)


class Rear(unittest.TestCase):
    def setUp(self):
        m = self.m = world(twist=(0.031, 0.056, 0.051))
        m.floor[: MID + 1] = False
        m.diag.update(
            registered=True,
            pose_model="INTEGRATED_BODY_VELOCITY_ASSUMED",
            state_t=5,
            short31=dict(t=5, net=[0.057, 0.004, -0.055]),
            support21=dict(corridor24=dict(net=[0.027, 0.002, -0.005], offset=[0.008, 0, -0.002])),
        )
        self.dist = np.zeros_like(m.floor, dtype=float)
        self.v = dict(
            status="UNKNOWN_GROUND",
            hits=[],
            missing31=dict(largest_missing_map_x_m=-0.1, largest_missing_edge_x_m=-0.1),
        )

    def ok(self, label="measured", cmd=(0.30, 0, 0.2)):
        return review(self.m, LIMIT, cmd, label, self.v, self.dist, self.m.twist)

    def test_forward_only(self):
        self.assertTrue(self.ok())
        for label in ("command", "front_clearance", "turn_only"):
            self.assertFalse(self.ok(label))
        for cmd in ((0.0, 0.0, 0.2), (-0.1, 0.0, 0.0), (0.30, 0.05, 0.0)):
            self.assertFalse(self.ok(cmd=cmd))
        self.v["missing31"]["largest_missing_map_x_m"] = 0.05
        self.assertFalse(self.ok())

    def test_hazards(self):
        for v in (self.m.down, self.m.weak):
            v[MID - 3, MID + 2] = True
            self.assertFalse(self.ok())
            v[:] = False
        self.v["hits"] = [(7, 0)]
        self.assertFalse(self.ok())
        self.v["hits"] = []
        self.dist[MID + 8, MID] = 0.6
        self.assertFalse(self.ok())
        self.m.occupied[MID + 7, MID] = True
        p = Follow(settings(), 0.86).step(make_row(1), self.m)
        self.assertEqual(p["why"], "TRAJECTORY_BLOCKED")

    def test_large_drift(self):
        self.m.diag["support21"]["corridor24"]["offset"][1] = 0.1
        self.assertFalse(self.ok())
        self.setUp()
        self.m.diag["short31"]["t"] = 4.0
        self.assertFalse(self.ok())
        self.setUp()
        self.m.diag["short31"]["net"][1] = 0.1
        self.assertFalse(self.ok())
