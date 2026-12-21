"""No DDS. Exercise the same controller used by the live worker."""

import unittest
from unittest.mock import Mock
import tests29
from field23 import cue
from tests17 import sample


class Recover35(unittest.TestCase):
    send = tests29.Session29.send

    def setUp(self):
        tests29.Session29.setUp(self)
        self.send(12)
        self.assertTrue(self.g.need_stop)

    def timeout(self):
        self.client.code = 3104
        self.send()
        self.client.code = 0
        self.n = len(self.client.commands)
        self.assertFalse(self.g.active)
        self.assertIsNone(self.g.fault)
        self.assertEqual(self.g.auto_task, 1)
        self.assertEqual(self.g.last, (0.0, 0.0, 0.0))

    def test_rpc_timeout_and_fresh_start(self):
        self.client.StopMove = Mock(side_effect=[3104, 3104, 0])
        self.timeout()
        self.assertEqual(self.client.StopMove.call_count, 3)
        self.client.GetState = Mock(wraps=self.client.GetState)
        self.send(4)
        self.assertEqual(len(self.client.commands), self.n)
        self.send(7)
        self.assertGreater(len(self.client.commands), self.n)
        self.assertTrue(self.client.GetState.called)
        self.assertEqual(self.g.session, (1, 1))
        self.assertTrue(self.g.active)
        ev = [q["event"] for q in self.log]
        self.assertLess(ev.index("QUIET"), ev.index("FRESH_BACK"))
        self.assertLess(ev.index("FRESH_BACK"), len(ev) - 1 - ev[::-1].index("FOLLOW"))

    def test_service_unreachable(self):
        self.timeout()
        orig = self.client.GetState
        self.client.GetState = lambda data: 3104
        self.send(18)
        self.assertEqual(len(self.client.commands), self.n)
        self.client.GetState = orig
        self.send(15)
        self.assertGreater(len(self.client.commands), self.n)

    def test_stop_failed(self):
        self.client.StopMove = lambda: 3104
        self.client.code = 3104
        self.send()
        n = len(self.client.commands)
        self.client.code = 0
        self.send(12)
        self.assertEqual(self.g.fault, "STOP_NOT_ACKNOWLEDGED")
        self.assertEqual(len(self.client.commands), n)

    def test_no_stop_evidence(self):
        self.timeout()
        for _ in range(23):
            self.t += 0.10
            self.g.tick()
        self.assertEqual(self.g.fault, "STOP_UNVERIFIED")
        self.send(12)
        self.assertEqual(len(self.client.commands), self.n)

    def test_other_fault_locked(self):
        self.client.code = 3102
        self.send()
        self.assertEqual(self.g.fault, "MOVE_RPC_ERROR")
        self.assertIsNone(self.g.auto_task)

    def test_long_gap_after_standstill(self):
        self.timeout()
        self.send(8, reason="LOST", tid=None)
        self.assertIsNone(self.g.verify)
        self.t += 4.7
        self.g.tick()
        self.send(12, reason="LOST", tid=None)
        self.send(7, reason="TRAJECTORY_BLOCKED")
        self.send(2)
        self.assertEqual(len(self.client.commands), self.n)
        self.send(4)
        self.assertGreater(len(self.client.commands), self.n)

    def test_manual_cancel(self):
        self.timeout()
        self.g.stop("OPERATOR")
        self.send(15)
        self.assertEqual(len(self.client.commands), self.n)
        self.assertIsNone(self.g.auto_task)

    def test_different_target_before_rearm(self):
        self.timeout()
        self.send(2)
        self.send(11, tid=9)
        self.assertEqual(len(self.client.commands), self.n)
        # A bare ID change cannot move the robot. Keep the original task waiting.
        self.assertEqual(self.g.auto_task,1)
        self.assertIsNotNone(self.g.wait34)
        self.assertFalse(self.g.active or self.g.need_stop)
        self.assertEqual(self.g.hits,0)

    def test_does_not_reuse_pre_stop_frames(self):
        self.timeout()
        p = self.g.frame
        self.g.view(dict(p, seq=p["seq"] + 1, t=self.t - 0.01, stamp=p["stamp"] + 1))
        self.assertEqual(self.g.hits, 0)

    def test_ui(self):
        row = dict(state="TRACK", follow6=dict(why="APPROACH"))
        self.assertIn("RECHECK", cue(row, dict(waiting35=True, auto_task=1, why="WAIT_FRESH"))[0])
        self.assertIn("FAULT", cue(row, dict(fault35="MOVE_RPC_ERROR"))[0])
