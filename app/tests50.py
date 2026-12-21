"""Offline regression suite including a spawned planner and the preview overlay."""

from pathlib import Path
import json, sys, tempfile, unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "core"), str(root)]
import numpy as np
from grid50 import M, N, D, Map, Scene, Observations, Target
from nav50 import Navigator, Local
from sim50 import grid
from lattice50 import sweep, dense
from worker50 import Worker


def case(k, count=100, kind="WALL", step=0.05):
    cells = [[i, 10] for i in range(2 - k, 22 - k)]
    g = dict(
        decision="PENDING",
        points=count,
        count=1,
        cells=cells,
        centre_mm=[(12 - k) * 50, 500, 270],
        kind42=kind,
        sign=1,
    )
    d = dict(
        evidence19=dict(clusters=[g], confirmed=[]),
        twist=[0.0, 0.0, 0.0],
        odom30=[step * k, 0.0, 0.0],
        strict32=True,
        map47=dict(epoch=1),
        scan_ns=k * 100000000,
    )
    return dict(
        seq=k,
        t_s=k / 10,
        task=1,
        state="TRACK",
        identity_check="SINGLE",
        status="OK",
        target_id=1,
        x_m=2.0,
        y_m=0.1,
        path=d,
        follow6=dict(why="APPROACH"),
        map17=dict(floor=[], occ=[], weak=[], drops=[]),
    )


class Checks(unittest.TestCase):
    def cleared(self, bulk=True, protect=False, unknown=False, n=4, raw=False):
        m = Map()
        p = np.zeros(3)
        x = np.array([[1.0, 0.0], [1.0, D], [1.0, -D]])
        f = np.array([[1.0, D], [1.0, -D], [1.0 - D, 0.0], [1.0 + D, 0.0]])
        e = x[:0]
        m.update(p, 0, x, e, x, bulk=x if bulk else e, other=e if bulk else x)
        for i in range(n):
            s = m.update(
                p,
                i * 0.1 + 0.1,
                e,
                f[:2] if unknown else f,
                x if raw else e,
                guard=x[:1] if protect else e,
            )
        return s.occ[M + 20, M], m

    def test_residual(self):
        v, m = self.cleared()
        self.assertFalse(v)
        self.assertEqual(len(m.inferred), 1)
        self.assertFalse(np.isfinite(m.layers[0, M + 20, M]))

    def test_wall_residual(self):
        self.assertTrue(self.cleared(bulk=False)[0])

    def test_no_floor(self):
        self.assertTrue(self.cleared(unknown=True)[0])

    def test_shadow_weak_and_pending(self):
        self.assertTrue(self.cleared(protect=True)[0])
        self.assertTrue(self.cleared(raw=True)[0])

    def test_four_scans(self):
        self.assertTrue(self.cleared(n=3)[0])

    def test_study(self):
        from nav50 import OcclusionStudy
        from worker50 import freeze

        z = OcclusionStudy((0.5, 0.3))
        r = case(1)
        r["identity"] = dict(candidates=[dict(id=1, box=[0, 1, 10, 20], secret=123)])
        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool))
        p = np.zeros(3)
        b = np.array([[1.0, 0.0]])
        self.assertFalse(z.update(r, p, s, (np.array([2.0, 0.0]), None, None), b))
        r.update(state="LOST", target_id=None, t_s=1)
        r["identity"]["candidates"][0]["box"] = [0, 1, 10, 11]
        wire = freeze(r, r["follow6"])
        self.assertNotIn("secret", wire)
        self.assertFalse(z.update(r, p, s, None, b[:0]))
        out = z.update(json.loads(wire), p, s, None, b)
        self.assertTrue(out["hint_route"])
        self.assertNotIn("cmd", out)
        self.assertNotIn("route", out)
        r.update(state="UNCERTAIN")
        self.assertEqual(z.update(r, p, s, None, b), dict(study="AMBIGUOUS"))
        r.update(state="LOST", task=2)
        self.assertFalse(z.update(r, p, s, None, b))

    def test_nine_then_ten(self):
        a = Observations()
        for k in range(1, 10):
            self.assertEqual(a.update(case(k))[-1], 0)
        self.assertEqual(a.update(case(10, kind="BULK"))[-1], 20)

    def test_interrupted_count(self):
        for c in (case(5, 99), case(4), case(6)):
            a = Observations()
            for k in range(1, 11):
                self.assertEqual(a.update(c if k == 5 else case(k))[-1], 0)

    def test_drop_cannot_borrow_wall(self):
        a = Observations()
        for k in range(1, 10):
            a.update(case(k))
        r = case(10)
        r["path"]["evidence19"]["clusters"][0]["sign"] = -1
        self.assertEqual(a.update(r)[-1], 0)

    def test_epoch(self):
        a = Observations()
        for k in range(1, 10):
            a.update(case(k))
        r = case(10)
        r["path"]["map47"]["epoch"] = 2
        self.assertEqual(a.update(r)[-1], 0)

    def test_no_spurious_wall(self):
        a = Observations()
        for k in range(1, 15):
            self.assertEqual(a.update(case(k, kind="BULK"))[-1], 0)

    def test_corrupt_legacy(self):
        r = case(1)
        r["path"]["evidence19"]["clusters"][0]["decision"] = "CONFIRMED"
        with self.assertRaises(ValueError):
            Observations().update(r)

    def test_memory_shift_and_clear(self):
        a = Map()
        p = np.zeros(3)
        q = np.array([[1.0, 0.0]])
        z = q[:0]
        a.update(p, 0.0, q, z, q)
        p[0] = 0.1
        self.assertTrue(a.update(p, 0.1, z, z, z).occ[M + 18, M])
        for n in range(2, 6):
            s = a.update(p, n * 0.1, z, q, z)
        self.assertFalse(s.occ[M + 18, M])

    def test_intermediate_footprint(self):
        blank = np.zeros((N, N), bool)
        blank[M + 9, M] = 1
        s = Scene(blank, ~blank)
        path = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2]])
        self.assertEqual(sweep(s, path), "CLEAR")
        self.assertEqual(sweep(s, dense(path)), "COLLISION")

    def test_target_stationary_in_odom(self):
        target = Target()
        for k in range(1, 11):
            r = case(k)
            r["x_m"] = 2.0 - k * 0.05
            xy, v, h = target.update(r, np.array(r["path"]["odom30"]))
        self.assertLess(np.linalg.norm(v), 0.0001)
        r["target_id"] = 2
        self.assertEqual(len(target.update(r, np.zeros(3))[2]), 1)

    def test_stop_after_loss_or_stale(self):
        a = Navigator()
        r = case(1)
        r["state"] = "LOST"
        self.assertEqual(a.step(r)["mode"], "NO_FIX")
        r = case(2)
        r["follow6"]["why"] = "PROCESS_STALE"
        self.assertFalse(any(a.step(r)["cmd"]))

    def test_no_rear_no_back(self):
        boxes = [(0.45, -0.55, 0.7, 0.55)]
        s = Scene(grid(boxes, np.zeros(3)), np.ones((N, N), bool))
        o = Local().decide(
            s,
            np.zeros(3),
            0.1,
            np.array([2.0, 0.0]),
            np.zeros(2),
            np.empty((0, 2)),
            np.zeros(3),
        )
        self.assertFalse(any(o["cmd"]))

    def test_overlap_no_escape(self):
        s = Scene(
            grid([(0.25, 0.08, 0.45, 0.3)], np.zeros(3)),
            np.ones((N, N), bool),
            rear=True,
        )
        o = Local().decide(
            s,
            np.zeros(3),
            0.1,
            np.array([2.0, 0.0]),
            np.zeros(2),
            np.empty((0, 2)),
            np.zeros(3),
        )
        self.assertEqual(o["mode"], "START_OVERLAP")
        self.assertFalse(any(o["cmd"]))

    def test_person_occupancy(self):
        occ = grid([(2.32, -0.12, 2.56, 0.12)], np.zeros(3))
        s = Scene(occ, np.ones((N, N), bool))
        o = Local().decide(
            s,
            np.zeros(3),
            0.1,
            np.array([2.44, 0.0]),
            np.zeros(2),
            np.empty((0, 2)),
            np.zeros(3),
        )
        self.assertEqual(o["mode"], "DRIVE")
        self.assertTrue(np.array_equal(s.occ[1:-1, 1:-1], occ[1:-1, 1:-1]))
        self.assertLess(o["route"][-1][0], 1.62)

    def test_protrusion_age(self):
        obs = Observations()
        for k in range(1, 20):
            r = case(k, kind="BULK", step=0.0)
            a = r["path"]["evidence19"]
            g = a["clusters"][0]
            g["cells"] = [[i, 10] for i in range(2, 20)]
            if k >= 10:
                g["cells"] += [[8, j] for j in range(2, 10)]
                g.update(decision="CONFIRMED", count=10)
                a["confirmed"] = g["cells"]
            _, hits, _, _, _ = obs.update(r)
            if k >= 10:
                self.assertEqual(
                    bool(np.any(np.linalg.norm(hits - [0.4, 0.1], axis=1) < 0.01)),
                    k == 19,
                )
                self.assertTrue(
                    np.any(np.linalg.norm(hits - [0.4, 0.5], axis=1) < 0.01)
                )

    def test_no_unexecuted_stall(self):
        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool))
        ctrl = Local()
        for k in range(28):
            o = ctrl.decide(
                s,
                np.zeros(3),
                k * 0.1,
                np.array([2.0, 0.0]),
                np.zeros(2),
                np.empty((0, 2)),
                np.zeros(3),
            )
            self.assertEqual(o["mode"], "DRIVE")

    def test_replan_when_person_bearing_drifts(self):
        # A committed straight route must be discarded as soon as the target
        # bearing moves, instead of finishing the old segment first.
        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool))
        ctrl = Local()
        first = ctrl.decide(
            s,
            np.zeros(3),
            0.1,
            np.array([2.0, 0.0]),
            np.zeros(2),
            np.empty((0, 2)),
            np.zeros(3),
        )
        self.assertEqual(first["mode"], "DRIVE")
        second = ctrl.decide(
            s,
            np.zeros(3),
            0.2,
            np.array([1.98, 0.35]),
            np.zeros(2),
            np.empty((0, 2)),
            np.zeros(3),
        )
        self.assertEqual(second["result"], "FOUND", second)
        self.assertEqual(second["mode"], "DRIVE", second)

    def test_applied_stall_still_recognized(self):
        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool))
        ctrl = Local()
        for k in range(22):
            o = ctrl.decide(
                s,
                np.zeros(3),
                k * 0.1,
                np.array([2.0, 0.0]),
                np.zeros(2),
                np.empty((0, 2)),
                np.zeros(3),
                applied_forward=0.15,
            )
        self.assertEqual(o["mode"], "STALLED")

    def test_stale_bridge(self):
        a = Navigator()
        for k in range(1, 11):
            r = case(k, step=0.0)
            o = a.step(r)
        self.assertGreater(o["occupied"], 0)
        for k in [11, 12, 14]:
            r = case(k, step=0.0)
            if k != 14:
                r["follow6"]["why"] = "PROCESS_STALE"
            o = a.step(r)
            self.assertTrue(o["edges"])
            if k != 14:
                self.assertFalse(any(o["cmd"]))
            self.assertEqual(len(a.obs.series), 1 if k == 14 else 0)
        r = case(15, step=0.0)
        r["path"]["map47"]["epoch"] = 99
        self.assertEqual(a.step(r)["occupied"], 0)

    def test_drop_preserved(self):
        obs = Observations()
        for k in range(1, 11):
            r = case(k, kind="DROP", step=0.0)
            a = r["path"]["evidence19"]
            g = a["clusters"][0]
            g["sign"] = -1
            if k == 10:
                g["cells"].append([7, 2])
                g.update(decision="CONFIRMED", count=10)
                a["confirmed"] = g["cells"]
            _, hits, _, _, _ = obs.update(r)
        self.assertTrue(np.any(np.linalg.norm(hits - [0.35, 0.1], axis=1) < 0.01))

    def test_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            w = Worker(Path(temp), 0.50, 0.3)
            r = case(1)
            w.submit(r, r["follow6"])
            w.close()
            self.assertEqual(
                json.loads((Path(temp) / "nav50.jsonl").read_text())["seq"], 1
            )

    def test_preview_guard(self):
        import preview50
        from types import SimpleNamespace

        with self.assertRaises(ValueError):
            preview50.session(SimpleNamespace(live=True), None, None, None)


class VisualTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from person53 import Target
        from person6 import settings
        from unittest.mock import patch

        self.t = Target(settings(), "follow", client=object())
        self.image = np.ones((1080, 1920, 3), np.uint8)
        self.v = SimpleNamespace(
            n_detected=1, overlap_review=None, encoder=lambda a: np.array([1.0, 0.0])
        )
        self.t.lock._new(self.person(309), 0.0)
        self.metric = dict(
            status="OK",
            x_m=3.35,
            y_m=0.0,
            range_m=3.35,
            xy_disagreement_m=0.02,
            bearing_deg=0.0,
            support=56,
        )
        stub = patch(
            "person6.estimate",
            side_effect=lambda *a, **kw: (self.metric.copy(), None, None),
        )
        stub.start()
        self.addCleanup(stub.stop)
        self.assertEqual(self.push(1, 309)["state"], "TRACK")

    def person(self, h, x=941):
        from follow.vision import Person

        mask = np.zeros((1080, 1920), bool)
        mask[248 : 248 + h, x : x + 80] = 1
        return Person(
            1,
            (x, 248, x + 80, 248 + h),
            0.9,
            np.array([1.0, 0.0] if h > 200 else [0.0, 1.0]),
            mask,
        )

    def push(self, n, h, x=941):
        row = case(n)
        for k in ["x_m", "y_m", "target_id", "state", "status"]:
            row.pop(k)
        self.t.update(
            row, self.image, self.v, [self.person(h, x)], np.empty((0, 3)), n / 10
        )
        return row

    def test_partial_fresh_match(self):
        r = self.push(2, 128)
        self.assertEqual(r["state"], "TRACK")
        self.assertEqual(r["visual53"]["result"], "UPPER_AND_DEPTH")
        self.assertFalse(r["identity"]["trajectory40"]["recent_updated"])
        self.assertTrue(np.array_equal(self.t.lock.recent, [1.0, 0.0]))
        self.assertEqual(self.push(3, 150)["state"], "TRACK")

    def test_duplicate_merge(self):
        from follow.vision import Person

        self.v.n_detected = 2
        self.v.overlap_review = {
            "count": 2,
            "duplicate_like": True,
            "box_iou": 0.67,
            "pair_cos": 0.90,
            "raw": [
                {"box": [941, 248, 1021, 557], "track_id": 1},
                {"box": [944, 250, 1018, 555], "track_id": 19},
            ],
        }
        p1 = self.person(309)
        p2 = Person(19, (944, 250, 1018, 555), 0.6, np.array([0.99, 0.01]), p1.mask.copy())
        row = case(2)
        for k in ["x_m", "y_m", "target_id", "state", "status"]:
            row.pop(k)
        self.t.update(row, self.image, self.v, [p1, p2], np.empty((0, 3)), 0.2)
        self.assertEqual(row["identity_check"], "SINGLE")
        self.assertEqual(row["target_id"], 1)
        self.assertEqual(row["detector_count"], 1)
        self.assertEqual(row["duplicate_merged"]["kept"], 1)
        self.assertEqual(row["duplicate_merged"]["dropped"], [19])

    def test_partial_foreground(self):
        self.metric.update(x_m=1.55, range_m=1.55)
        for i in range(2, 115):
            r = self.push(i, 163)
            self.assertEqual(r["state"], "PARTIAL")
            self.assertEqual(r["target_id"], 1)
            self.assertNotIn("x_m", r)
            self.assertNotIn("range_m", r)
            self.assertEqual(self.t.ranges.last[1], 3.35)
        self.metric.update(x_m=3.35, range_m=3.35)
        self.assertEqual(self.push(115, 309)["state"], "TRACK")
        self.assertEqual(self.t.lock.calls, 0)

    def test_partial_missing_and_ambiguous(self):
        self.metric = {"status": "TWO_LAYERS"}
        r = self.push(2, 128)
        self.assertEqual(r["state"], "PARTIAL")
        self.assertEqual(r["status"], "TWO_LAYERS")
        self.assertFalse(any(Navigator().step(r)["cmd"]))
        self.v.n_detected = 2
        self.v.overlap_review = {
            "raw": [
                {"box": [941, 248, 1021, 376], "track_id": 1},
                {"box": [942, 249, 1020, 380]},
            ]
        }
        self.assertEqual(self.push(3, 128)["state"], "REVIEW")
        self.assertEqual(self.t.lock.tid, 1)

    def test_weak_partial_appearance(self):
        self.v.encoder = lambda a: (
            np.array([1.0, 0.0]) if a.shape[1] > 75 else np.array([0.0, 1.0])
        )
        self.t.patch = self.t.patch[:, :65]
        r = self.push(2, 128)
        self.assertEqual(r["visual53"]["result"], "PARTIAL_APPEARANCE")
        self.assertNotIn("range_m", r)

    def test_reset(self):
        self.push(2, 165)
        self.t.clear("")
        self.assertIsNone(self.push(3, 163)["target_id"])
        self.assertIsNone(self.t.patch)

    def test_jump(self):
        self.assertIsNone(self.push(2, 128, 300)["target_id"])

    def test_id_gap(self):
        self.assertIsNone(self.push(4, 128)["target_id"])

    def test_missing_detection(self):
        self.v.n_detected = 0
        row = case(2)
        self.t.update(row, self.image, self.v, [], None, 0.2)
        self.assertIsNone(row["target_id"])
        self.assertIsNone(self.t.chain.last)

    def new_id(self, n, h=163, x=941):
        from unittest.mock import patch

        p = self.person(h, x)
        p.tid = 4
        r = dict(seq=n, task=1, t_s=n / 10)
        with patch(
            "person53.estimate",
            side_effect=lambda *a, **k: (self.metric.copy(), None, None),
        ):
            self.t.update(r, self.image, self.v, [p], np.empty((0, 3)), n / 10)
        return r

    def test_new_id_requires_three(self):
        for n in (2, 3):
            r = self.new_id(n)
            self.assertEqual(r["relink54"]["hits"], n - 1)
            self.assertEqual(self.t.lock.tid, 1)
            self.assertIsNone(r["target_id"])
        r = self.new_id(4)
        self.assertEqual(r["state"], "REBOUND")
        self.assertEqual(r["target_id"], 4)
        self.assertNotIn("x_m", r)
        r = self.new_id(5)
        self.assertEqual(r["visual53"]["result"], "UPPER_AND_DEPTH")
        self.assertEqual(r["state"], "TRACK")
        self.assertTrue(np.array_equal(self.t.lock.anchor, [1.0, 0.0]))
        self.assertEqual(self.t.lock.calls, 0)
        self.assertEqual(self.new_id(7)["relink54"]["hits"], 1)
        self.new_id(8)
        self.new_id(9)
        self.assertEqual(self.new_id(10)["state"], "TRACK")

    def test_box_depth_does_not_transfer(self):
        self.metric.update(x_m=1.55, range_m=1.55)
        for n in range(2, 14):
            r = self.new_id(n)
            self.assertEqual(r["relink54"]["result"], "DISTANCE_CHANGED")
            self.assertIsNone(r["target_id"])
        self.metric.update(x_m=3.35, range_m=3.35)
        self.new_id(14)
        self.new_id(15)
        self.assertEqual(self.new_id(16)["state"], "REBOUND")

    def test_interrupted(self):
        self.new_id(2)
        self.new_id(3)
        self.assertEqual(self.new_id(5)["relink54"]["hits"], 1)
        self.metric = {"status": "TWO_LAYERS"}
        self.assertEqual(self.new_id(6)["relink54"]["hits"], 0)
        self.assertEqual(self.t.lock.tid, 1)

    def test_real_rival(self):
        self.v.n_detected = 2
        self.v.overlap_review = {
            "raw": [
                {"box": [941, 248, 1021, 411], "track_id": 4},
                {"box": [949, 259, 1045, 427]},
            ]
        }
        for n in range(2, 6):
            self.assertEqual(self.new_id(n)["relink54"]["result"], "BOX_CONFLICT")
        self.assertEqual(self.t.lock.tid, 1)

    def test_weak_and_reset(self):
        self.t.patch = self.t.patch[:, :60]
        self.v.encoder = lambda a: (
            np.array([1.0, 0.0]) if a.shape[1] > 75 else np.array([0.0, 1.0])
        )
        for n in range(2, 5):
            self.assertEqual(self.new_id(n)["relink54"]["result"], "UPPER_WEAK")
        self.t.clear("")
        self.assertNotIn("relink54", self.new_id(5))
        self.assertIsNone(self.t.lock.tid)

    def test_new_id_other_position(self):
        self.assertNotIn("relink54", self.new_id(2, x=300))

    def occlude(self):
        for i in range(2, 10):
            self.v.n_detected = 2
            self.v.overlap_review = {
                "raw": [
                    {"box": [941, 248, 1021, 411], "track_id": 1},
                    {"box": [940, 240, 1030, 556], "track_id": 5, "confidence": 0.9},
                ]
            }
            r = self.push(i, 163)
            self.assertEqual(r["visual53"]["result"], "BOX_CONFLICT")
            self.assertEqual(r["target_id"], 1)
        self.v.n_detected = 1
        self.v.overlap_review = None

    def test_same_id_depth_rebuild(self):
        self.occlude()
        for i in [10, 11]:
            r = self.push(i, 163)
            self.assertEqual(r["resume55"]["votes"], i - 9)
            self.assertEqual(r["target_id"], 1)
            self.assertNotIn("range_m", r)
            self.assertFalse(any(Navigator().step(r)["cmd"]))
        self.metric.update(x_m=3.32, range_m=3.32)
        r = self.push(12, 163)
        self.assertEqual(r["resume55"]["result"], "DEPTH_RESTORED")
        self.assertEqual(r["range_m"], 3.32)
        self.assertEqual(self.t.ranges.last[1], 3.32)
        self.assertEqual(self.push(13, 163)["state"], "TRACK")
        self.assertEqual(self.t.lock.calls, 0)

    def test_depth_gap_bad_frame(self):
        self.occlude()
        self.push(10, 163)
        self.push(11, 163)
        self.metric["status"] = "TWO_LAYERS"
        self.assertNotIn("range_m", self.push(12, 163))
        self.metric["status"] = "OK"
        self.assertEqual(self.push(13, 163)["resume55"]["votes"], 1)
        self.t.clear("")
        self.assertIsNone(self.push(14, 163)["target_id"])

    def test_weak_extension_checks(self):
        self.v.n_detected = 2
        other = dict(box=[940, 247, 1023, 550], confidence=0.12)
        self.v.overlap_review = {
            "raw": [{"box": [941, 248, 1021, 411], "track_id": 1}, other]
        }
        r = self.push(2, 163)
        self.assertEqual(r["resume55"]["weak_extensions"], [0.12])
        self.assertEqual(r["visual53"]["result"], "UPPER_AND_DEPTH")
        other["track_id"] = 4
        self.assertEqual(self.push(3, 163)["state"], "REVIEW")
        other.pop("track_id")
        other["confidence"] = 0.81
        self.assertEqual(self.push(4, 163)["state"], "REVIEW")
        other.update(confidence=0.12, box=[895, 247, 990, 560])
        self.assertEqual(self.push(5, 163)["state"], "REVIEW")
        other.update(box=[940, 247, 1023, 550])
        self.metric.update(x_m=1.2, range_m=1.2)
        self.assertNotIn("range_m", self.push(6, 163))

    def test_depth_sequence_scope(self):
        from resume55 import Fresh

        f = Fresh()
        for n, tid in [(10, 1), (11, 1), (12, 2), (14, 2), (15, 2)]:
            row = dict(task=1, seq=n, target_id=tid, x_m=2.93, y_m=0.20)
            self.assertEqual(f.check(row, n / 10, (0, 2.9, 0.2), 3), "DEPTH_REBUILD")


class Integration56(unittest.TestCase):
    def setUp(self):
        from follow56 import Follow
        from tests17 import settings, MockClient
        from drive56 import Guard
        from service54 import Service

        self.controller = Follow(settings(), 0.86)
        self.t = 22.0
        self.events = []
        self.client = MockClient()
        self.guard = Guard(
            self.client,
            self.events.append,
            lambda: self.t,
            short_goal=0.86,
            auto_follow=True,
        )
        self.guard.service = Service(self.guard, {}, True, lambda: self.t)
        self.seq = 0
        self.floor = (
            np.moveaxis(np.mgrid[-20:61, -28:29], 0, -1).reshape(-1, 2).tolist()
        )

    def send(
        self, count=1, px=0, d=3.0, identity="SINGLE", danger=False, stamp_delta=0
    ):
        from tests17 import make_row, world, MID, sample
        from drive56 import verified

        for _ in range(count):
            self.t += 0.10
            self.seq += 1
            r = make_row(self.seq, d=d, px=px)
            r.update(identity_check=identity)
            m = world((0.4, 0)) if danger else world()
            cells = (np.argwhere(m.occupied) - MID).tolist()
            cluster = dict(
                decision="CONFIRMED",
                points=200,
                count=10,
                cells=cells,
                centre_mm=[400, 0, 330],
                kind42="BULK",
                sign=1,
            )
            m.diag.update(
                strict32=True,
                map47=dict(epoch=1),
                odom30=[0.0, 0.0, 0.0],
                scan_ns=r["stamp_ns"] + stamp_delta,
                evidence19=dict(confirmed=cells, clusters=[cluster] if cells else []),
            )
            r.update(path=dict(m.diag, twist=m.twist), map17=dict(floor=self.floor))
            p = self.controller.step(r, m)
            p["t"] = self.t - 0.04
            json.dumps(p, allow_nan=False)
            if p["valid"]:
                self.assertTrue(verified(p), p)
            g = self.guard
            g.state(sample(self.t))
            if self.t - g.service.checked > 0.7:
                g.service.refresh("follow")
            g.view(p)
            g.auto_start(lambda: None, lambda: False)
            g.tick()
        return p

    def test_auto_stop_resume(self):
        self.send(13)
        n = len(self.client.commands)
        self.assertGreater(n, 0)
        self.assertFalse(self.send(identity="TARGET_UNCERTAIN")["valid"])
        self.assertGreater(self.client.stops, 0)
        self.assertEqual(self.guard.auto_task, 1)
        self.send(19)
        self.assertGreater(len(self.client.commands), n)
        self.guard.stop("OPERATOR")
        n = len(self.client.commands)
        self.send(12)
        self.assertEqual(len(self.client.commands), n)

    def test_hold_and_reapproach(self):
        self.send(12)
        self.assertEqual(self.send(9, d=0.91)["why"], "AT_DISTANCE")
        n = len(self.client.commands)
        self.send(12)
        self.assertGreater(len(self.client.commands), n)

    def test_close_stop(self):
        self.send(12)
        p = self.send(danger=True)
        self.assertFalse(any(p["cmd"]))
        self.assertGreater(self.client.stops, 0)

    def test_offset_not_a_veto(self):
        for px in (-360, -339, -338, -337, 337, 338, 339, 360):
            p = self.send(px=px)
            self.assertTrue(p["valid"], (px, p))
            self.assertIn(p["why"], ("NAV_DRIVE", "NAV_PIVOT"))

    def test_scan_binding(self):
        self.assertFalse(self.send(stamp_delta=1)["valid"])

    def test_motion_proof(self):
        from drive56 import verified

        q = self.send()
        self.assertTrue(q["valid"])
        a = q["corridor38"]
        for key, value in (
            ("width_m", 0.41999),
            ("route_width_m", 0.419),
            ("identity", "REVIEW"),
            ("task", 2),
            ("track", 7),
            ("seq", 8),
            ("stamp", 1),
            ("cmd", [0.0, 0.0, 0.0]),
            ("scale", 2.0),
        ):
            self.assertFalse(verified(dict(q, corridor38=dict(a, **{key: value}))), key)
        self.assertTrue(
            verified(dict(q, corridor38=dict(a, width_m=0.42, route_width_m=0.42)))
        )
        self.assertFalse(verified(dict(q, corridor38=None)))

    def test_recheck_footprint_and_turn(self):
        from lattice50 import corridor56

        a = np.zeros((N, N), bool)
        path = dense(np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]))
        for off, ok in ((4, False), (5, True)):
            a.fill(False)
            a[M : M + 37, [M - off, M + off]] = True
            s = Scene(a, ~a)
            self.assertEqual(corridor56(s, path) >= 0.42, ok)
            self.assertLess(
                corridor56(
                    s, dense(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2]]))
                ),
                0.42,
            )

    def test_watchdog(self):
        self.send(12)
        self.t += 0.35
        self.guard.tick()
        self.assertFalse(self.guard.active)
        self.assertGreater(self.client.stops, 0)

    def test_search_is_only_opt_in_and_turn_only(self):
        from tests43 import missing, grid
        from tests17 import make_row, settings
        from seek43 import Search
        from drive56 import verified

        search = Search(settings())
        for k in range(1, 15):
            r = make_row(k, d=3.0, px=130) if k <= 3 else missing(k)
            m = grid()
            m.diag.update(registered=True, map47=dict(epoch=1), scan_ns=r["stamp_ns"])
            m.diag["evidence19"]["confirmed"] = []
            r.update(path=dict(m.diag, twist=m.twist), map17=dict(floor=self.floor))
            pkt = self.controller.step(r, m, search=search)
            search.remember(r, pkt)
        self.assertIn("search43", pkt)
        self.assertEqual(pkt["cmd"][:2], [0.0, 0.0])
        self.assertTrue(verified(dict(pkt, t=2.0), auto_search=True), pkt)
        self.assertFalse(verified(dict(pkt, t=2.0)))

    def test_separate_roles(self):
        import panel56, preview50
        from unittest.mock import patch
        from types import SimpleNamespace

        for mode, live in (("observe", False), ("follow", True)):
            args = SimpleNamespace(
                interface="eth0",
                domain=0,
                state="low",
                sdk_root=None,
                live=live,
                auto_follow=live,
                auto_low=live,
                distance=0.86,
            )
            with patch.object(panel56.subprocess, "Popen") as popen:
                panel56.start(args, Path("/tmp"), mode)
                cmd = popen.call_args.args[0]
                self.assertEqual(cmd[5], mode)
                self.assertTrue(cmd[4].endswith("/sport56.py"))
                self.assertEqual("--auto-low" in cmd, live)
                self.assertEqual("--auto-follow" in cmd, live)

    def test_live_parse(self):
        import preview50
        from unittest.mock import patch
        import os

        with (
            patch.dict(os.environ, {"DISPLAY": ":0", "DASHSCOPE_API_KEY": "test"}),
            patch.object(sys.stdin, "isatty", return_value=True),
        ):
            for mode in ["--live", "--preview"]:
                with patch.object(
                    sys,
                    "argv",
                    ["test", mode, "follow"]
                    + (["--auto-follow"] if mode == "--live" else []),
                ):
                    a = preview50.parse()
                    self.assertEqual(a.auto_low, mode == "--live")
                    self.assertEqual(a.seconds, 0 if a.live else 30)
                    self.assertEqual(a.distance, 0.86)


if __name__ == "__main__":
    unittest.main(verbosity=2)
