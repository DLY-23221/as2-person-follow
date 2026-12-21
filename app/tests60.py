"""Offline regression tests. No network, real camera or motion client."""

import sys, tempfile, unittest, copy, json
from pathlib import Path
from unittest.mock import patch

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base.parent / "core"), str(base.parent)]
import numpy as np
import tests58
from grid50 import Scene, N, rot
from recovery57 import linear_exit, straight
from drive56 import verified
from maps57 import inventory, winner60
from place47 import atomic
from layers60 import Trace, hud60
from edge60 import EdgeReview


def subject():
    b = [250, 100, 500, 700]
    q = [190, 300, 258, 480]
    return dict(
        task=1,
        target_id=7,
        track_ids=[7],
        box=b,
        detector_count=2,
        state="TRACK",
        conf=0.9,
        identity_check="TARGET_OVERLAP",
        t_s=1.0,
        identity=dict(
            reason="ACCEPTED",
            prior_id=7,
            last_seen_age_s=0.1,
            previous_state="TRACK",
            candidates=[
                dict(
                    id=7,
                    gate="ELIGIBLE",
                    box=b,
                    combined_cos=0.8,
                    anchor_cos=0.8,
                    recent_cos=0.8,
                )
            ],
        ),
        overlap_review=dict(
            raw=[
                dict(box=b, confidence=0.9, track_id=7, target_cos=1, score=0.8),
                dict(box=q, confidence=0.72, track_id=None, target_cos=0.1, score=0.15),
            ]
        ),
    )


def check(r):
    review = EdgeReview()
    review.apply(dict(subject(), identity_check="SINGLE", t_s=0.9))
    review.apply(r)
    return r["identity_check"]


class New(unittest.TestCase):
    def test_edge(self):
        self.assertEqual(check(subject()), "DISTINCT")
        for delta in (
            dict(box=[195, 300, 370, 480]),
            dict(score=0.75),
            dict(target_cos=0.8),
            dict(score=None),
        ):
            r = subject()
            r["overlap_review"]["raw"][1].update(delta)
            self.assertEqual(check(r), "TARGET_OVERLAP")
        for delta in (
            dict(task=2),
            dict(t_s=1.6),
            dict(people39=dict(others=[dict(relation="FOREGROUND")])),
        ):
            self.assertEqual(check(dict(subject(), **delta)), "TARGET_OVERLAP")

    def test_envelope(self):
        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool), yaw=0.767, rear=True)
        s.exit57 = True
        for point, ok in [
            ([0.33, -0.253], True),
            ([0.33, -0.244], False),
            ([0.35, 0], False),
            ([-0.6, 0.19], False),
        ]:
            s.hits = np.array([point]) @ rot(s.yaw).T
            self.assertEqual(linear_exit(s, straight(s, -0.22)), ok)
        s.hits = np.zeros((0, 2))
        v = straight(s, -0.22)
        v[-1, 2] += 0.001
        self.assertFalse(linear_exit(s, v))
        s.rear = False
        self.assertFalse(linear_exit(s, straight(s, -0.22)))

    def test_backup_recheck_keeps_receding(self):
        # Seq 644-662 of 223229 run: an active retreat was re-checked with the
        # strict front band, vetoed, cancelled and restored every frame, so the
        # robot never reversed. The re-check must keep receding semantics.
        from nav50 import Local

        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool), yaw=0.0, rear=True)
        s.live60 = True
        s.hits = np.array([[0.35, 0.0]])
        ctrl = Local()
        ctrl.back = (np.zeros(2), np.array([-1.0, 0.0]), 0.15, 0.0)
        ctrl.spent60 = (np.zeros(2), np.array([1.0, 0.0]))
        for t in (0.1, 0.2, 0.3):
            o = ctrl.decide(
                s,
                np.zeros(3),
                t,
                np.array([2.0, 0.0]),
                np.zeros(2),
                np.empty((0, 2)),
                np.zeros(3),
            )
            self.assertEqual(o["mode"], "BACKUP", (t, o))

    def test_long_wait(self):
        h = tests58.Checks58()
        h.setUp()
        h.warm()
        for i in range(143):
            h.feed()
        self.assertEqual(h.r["rear58"]["reason"], "SUPPORTED")
        self.assertEqual(h.r["rear58"]["source"], "ONLINE_MAP")
        p = h.feed()
        self.assertEqual(p["why"], "BACKUP57", h.r["nav50"]["mode"])
        self.assertTrue(verified(p))
        self.assertTrue(h.guard.accepts(p))
        self.assertFalse(h.feed(obs=True)["valid"])

    def test_straight_then_replan(self):
        h = tests58.Checks58()
        h.setUp()
        h.warm()
        import maps57

        orig = maps57.integrate

        def margin(s, r):
            orig(s, r)
            s.hits = np.array([[0.319, -0.241]]) @ rot(s.yaw).T

        with patch.object(maps57, "integrate", margin):
            x = 0.0
            log = []
            seen_backup = False
            for i in range(120):
                p = h.feed(x, run=True, blocked=False)
                log.append((h.r["nav50"]["mode"], p["why"], h.guard.reason()))
                x += min(0, h.guard.last[0]) * 0.1
                if log[-1][0] == "BACKUP":
                    seen_backup = True
                if seen_backup and log[-1][0] == "PREPARE_BACKUP":
                    break
            self.assertTrue(seen_backup, log)
            self.assertEqual(log[-1][0], "PREPARE_BACKUP", log)
            self.assertTrue(-0.21 < x < -0.16, log)
        for i in range(120):
            p = h.feed(x, run=True, blocked=False)
            mode = h.r["nav50"]["mode"]
            x += min(0, h.guard.last[0]) * 0.1
            if mode == "DRIVE":
                break
        self.assertEqual(mode, "DRIVE", (mode, x))

    def test_fusion(self):
        from maps57 import integrate
        from grid50 import M
        from tests57 import scanframe

        r, g = scanframe(1)
        live = np.zeros((N, N), bool)
        live[M + 8, M] = True
        s = Scene(live, np.ones_like(live))
        r["place57"] = dict(epoch=1, walls=[[11, 0]], floor=[[8, 0]])
        before = s.cost.copy()
        integrate(s, r)
        self.assertTrue(s.occ[M + 8, M])
        np.testing.assert_equal(s.cost, before)
        self.assertEqual(r["usage57"]["prior_masked"], 2)
        r["place57"]["epoch"] = 2
        integrate(s, r)
        self.assertEqual(r["usage57"]["prior_policy"], "POSE_MISMATCH")
        np.testing.assert_equal(s.cost, before)

    def test_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = np.array([[i, i % 7, 0, 6, 2] for i in range(50)], np.int32)
            for name in ("a", "b"):
                folder = root / "as2_shared" / name
                folder.mkdir(parents=True)
                atomic(folder / "current.npz", rows)
            self.assertEqual(inventory(root)["total"], 2)
            self.assertEqual(inventory(root)["unique"], 1)
        a, b, c = (
            ("a", None, None, 0.7),
            ("b", None, None, 0.74),
            ("c", None, None, 0.9),
        )
        self.assertIsNone(winner60([b, a]))
        self.assertEqual(winner60([a, b, c])[0], "c")

    def test_hud(self):
        r, _ = tests58.row(5)
        r["path"]["odom30"] = np.asarray(r["path"]["odom30"])
        r["map17"]["floor50"] = np.asarray(r["map17"]["floor"])
        o = {}
        Trace().attach(o, r)
        json.dumps(o, allow_nan=False)
        p = np.zeros((334, 334, 3), np.uint8)
        hud60(
            p,
            r,
            lambda a: np.rint([167, 248] - np.asarray(a)[:, ::-1] * 64).astype(int),
        )
        self.assertTrue(p.any())
        self.assertTrue(o["layers60"][3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
