"""R6.29, with synthetic inputs and a saved five-point regression fixture."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tests17 import world, make_row, sample, MockClient
from drive6 import Guard
from service54 import Service
from person6 import settings
from follow17 import Follow, RecordedBank, refine
from evidence19 import Confirmation
from limits6 import check_state, MAX_V, MAX_SPEED_XY, CLOSE_SPEED
from path6 import MID
from joint_rx29 import packet
from joints29 import MotionWindow, Reader, matched
from models14 import moving_parts, link_poses


class Session29(unittest.TestCase):
    def setUp(self):
        self.t = 200.0
        self.f = Follow(settings(), 0.86)
        self.log = []
        self.client = MockClient()
        self.g = Guard(self.client, self.log.append, lambda: self.t, short_goal=0.86, auto_follow=True)
        self.g.service = Service(self.g, {}, True, lambda: self.t)
        self.seq = 0

    def send(self, n=1, reason=None, tid=1, task=1, distance=2.0):
        for _ in range(n):
            self.t += 0.1
            self.seq += 1
            g = self.g
            g.state(sample(self.t))
            if self.t - g.service.checked > 0.7:
                g.service.refresh("follow")
            r = make_row(self.seq, tid=tid or 1, d=distance)
            r["task"] = task
            p = self.f.step(r, world())
            if reason:
                p.update(why=reason, valid=False, track=tid, cmd=[0.0, 0.0, 0.0])
            g.view(dict(p, t=self.t - 0.04))
            g.auto_start(lambda: None, lambda: False)
            g.tick()

    def test_auto_hold_resume_and_cancel(self):
        self.send(12)
        self.assertTrue(self.client.commands)
        self.assertTrue(all(a["automatic"] for a in self.log if a["event"] == "START"))
        self.assertLessEqual(max(c[0] for c in self.client.commands), 0.30)
        n = len(self.client.commands)
        self.send(9, distance=0.91)
        self.assertEqual(len(self.client.commands), n)
        self.send(6)
        self.assertGreater(len(self.client.commands), n)
        self.g.stop("OPERATOR")
        n = len(self.client.commands)
        self.send(18)
        self.assertEqual(len(self.client.commands), n)
        self.g.new_task(2)
        self.send(3)
        self.assertEqual(len(self.client.commands), n)
        self.send(9, task=2)
        self.assertGreater(len(self.client.commands), n)

    def test_overlap_and_reid(self):
        self.send(12)
        n = len(self.client.commands)
        self.send(reason="TARGET_OVERLAP")
        self.assertTrue(self.g.active)
        self.send(2)
        self.assertEqual(len(self.client.commands), n)
        self.send(8)
        self.assertGreater(len(self.client.commands), n)
        n = len(self.client.commands)
        self.send(25, reason="LOST", tid=None)
        self.assertEqual(self.g.auto_task, 1)
        self.send(2, reason="CONFIRM", tid=None)
        self.send(reason="REBOUND", tid=6)
        self.assertEqual(len(self.client.commands), n)
        self.send(9, tid=6)
        self.assertGreater(len(self.client.commands), n)
        self.assertEqual(self.g.session, (1, 6))

    def test_obstacle_and_fault(self):
        self.send(10, reason="TRAJECTORY_BLOCKED")
        self.assertFalse(self.client.commands)
        self.send(12)
        self.assertTrue(self.client.commands)
        n = len(self.client.commands)
        self.send(12, reason="TRAJECTORY_BLOCKED")
        self.assertEqual(len(self.client.commands), n)
        self.send(8)
        self.assertGreater(len(self.client.commands), n)
        self.t += 0.05
        self.g.state(sample(self.t, speed=1.501))
        self.g.tick()
        self.assertIsNone(self.g.auto_task)
        n = len(self.client.commands)
        self.send(15)
        self.assertEqual(len(self.client.commands), n)

    def test_no_auto_after_cancel_even_before_first_lock(self):
        self.g.stop("OPERATOR")
        self.send(12)
        self.assertFalse(self.client.commands)

    def test_target_edge_depth_and_rebound(self):
        self.send(12)
        for reason in ("TARGET_EDGE", "NO_MASK_OR_SCAN", "RANGE_JUMP"):
            n = len(self.client.commands)
            self.send(6, reason=reason)
            self.assertEqual(len(self.client.commands), n)
            self.send(9)
            self.assertGreater(len(self.client.commands), n)
        self.send(reason="REID_RECHECK")
        self.send(reason="REBOUND", tid=2)
        self.assertEqual(self.g.auto_task, 1)
        self.send(9, tid=2)
        self.assertEqual(self.g.session, (1, 2))
        self.send(1, tid=3)
        # A bare ID change cannot move the robot. Keep the original task waiting.
        self.assertEqual(self.g.auto_task,1)
        self.assertIsNotNone(self.g.wait34)
        self.assertFalse(self.g.active or self.g.need_stop)
        self.assertEqual(self.g.hits,0)

    def test_horizontal_only(self):
        self.assertEqual((MAX_SPEED_XY, MAX_V, CLOSE_SPEED), (1.5, 0.30, 0.10))
        for speed in (0.331888, 0.8, 0.801, 0.90, 1.499, 1.5):
            self.assertEqual(check_state(sample(1.0, speed), 1.0), "OK")
        self.assertEqual(check_state(sample(1.0, 1.501), 1.0), "FEEDBACK_LIMIT")


class Echo29(unittest.TestCase):
    def test_424_first_nine_and_tenth(self):
        pts = [
            [402, 38, -164, 394, 42, -170, 146, 143, 8, 1, 17],
            [409, 37, -179, 401, 41, -185, 131, 128, 8, 1, 17],
            [411, 36, -183, 403, 40, -189, 127, 124, 8, 1, 17],
            [410, 34, -197, 402, 38, -203, 113, 110, 8, 1, 17],
            [410, 33, -197, 402, 37, -203, 113, 109, 8, 1, 17],
        ]
        bank = RecordedBank()
        for twist in ((0.0, 0.0, 0.0), (0.03630277, -0.006616, 0.009587)):
            cc = Confirmation()
            for i in range(1, 11):
                g = world((0.4, 0.05), twist=twist)
                g.diag.update(
                    near18=pts,
                    near18_total=5,
                    near18_truncated=False,
                    anchor_match=1.0,
                    imu_error=0.0,
                    scan_ns=i * 100000000,
                )
                refine(g, i * 0.1, cc, bank, i)
                cluster = g.diag["evidence19"]["clusters"][0]
                self.assertEqual(cluster["decision"], "PENDING" if i < 10 else "CONFIRMED")
                self.assertEqual(g.occupied[MID + 8, MID + 1], i == 10)

    def test_novel_and_upright(self):
        from risk22 import physical_risk

        for height, expected in [([90, 100, 110], "NEAR_RISK"), ([90, 110, 130, 150], "UPRIGHT")]:
            pts = np.array([[400, 40, z] for z in height])
            why, _ = physical_risk(
                pts, pts, pts[:, 2], [(8, 1)], np.ones(len(pts)) * 3, None, (0.1, 0.0, 0.0), pts
            )
            self.assertEqual(why, expected)


class Joints29(unittest.TestCase):
    def make(self):
        info = SimpleNamespace(source_timestamp=123400000000, publishers=1, publication_handle=1)
        rows = []
        for i in range(16):
            info.source_timestamp += 10000000
            angles = [0.05, 0.55, -1.3, 0.01 + 0.001 * i, 0.7, -1.4, 0.08, 0.55, -1.3, 0.09, 0.7, -1.4]
            msg = SimpleNamespace(tick=1000 + i * 10, motor_state=[SimpleNamespace(q=q) for q in angles])
            rows.append(packet(msg, 20.0 + i * 0.01, info))
        return rows

    def test_fk_and_mapping(self):
        rows = self.make()
        seq = MotionWindow(rows)
        q = seq.sample(np.array([20.02]))
        self.assertAlmostEqual(q["FL_hip_joint"][0], 0.012)
        self.assertAlmostEqual(q["RR_hip_joint"][0], 0.08)
        self.assertAlmostEqual(q["RL_hip_joint"][0], 0.09)
        rng = np.random.default_rng(7)
        pts = rng.uniform(-0.5, 0.5, (3000, 3))
        pts[0] = link_poses(q)["FL_foot"][0][0]
        dt = np.linspace(-0.10, 0, len(pts))
        hit = matched(pts, dt, 20.12, seq)
        self.assertTrue(hit[0])
        self.assertTrue(np.array_equal(hit, moving_parts(pts, dt, 20.12, seq)))
        with tempfile.TemporaryDirectory() as folder:
            rd = Reader(Path(folder))
            self.assertIsNone(rd.scan(pts, dt, 20.12)[0])
            rd.path.write_text("".join(json.dumps(a) + "\n" for a in rows))
            self.assertTrue(np.array_equal(hit, rd.scan(pts, dt, 20.12)[0]))
            self.assertIsNone(rd.scan(pts, dt, 21.0)[0])

    def test_invalid(self):
        rows = self.make()
        with self.assertRaises(ValueError):
            MotionWindow(rows[:3] + rows[8:])
        rows[3]["q"][2] = 0.0
        with self.assertRaises(ValueError):
            MotionWindow(rows)
