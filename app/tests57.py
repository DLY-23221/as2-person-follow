import unittest, sys, math, tempfile, copy, json
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base.parent / "core"), str(base.parent)]
import numpy as np
import tests50 as t
from tests43 import missing, grid
from tests17 import sample, settings, make_row
from recovery57 import Search, plausible, observe
from drive56 import verified
from maps57 import integrate, Catalogue
from grid50 import Scene, N, M, rot
from lattice50 import sweep
from unittest.mock import patch


def scanframe(k, yaw=0.0, state="WAIT", task=1):
    r = missing(k, None, task, state)
    m = grid(yaw)
    m.diag.update(registered=True, map47=dict(epoch=1), scan_ns=r["stamp_ns"])
    m.diag["evidence19"]["confirmed"] = []
    floor = np.moveaxis(np.mgrid[-20:60, -25:26], 0, -1).reshape(-1, 2).tolist()
    r.update(path=dict(m.diag, twist=m.twist), map17=dict(floor=floor))
    return r, m


class Tests(unittest.TestCase):
    def setUp(self):
        self.h = t.Integration56()
        self.h.setUp()
        self.search = Search(settings())

    def plan(self, k, yaw=0, state="WAIT", task=1, **extra):
        r, m = scanframe(k, yaw, state, task)
        r.update(extra)
        p = self.h.controller.step(r, m, search=self.search)
        self.search.remember(r, p)
        p["t"] = self.h.t - 0.04
        self.r = r
        json.dumps(p, allow_nan=False)
        return p

    def test_margin_recovery(self):
        from recovery57 import margin_recovery

        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool), rear=True)
        s.hits = np.array([[0.431, 0.0]])
        target = np.array([3.0, 0.0])
        self.assertIsNotNone(margin_recovery(s, target))
        s.rear = False
        self.assertIsNone(margin_recovery(s, target))
        s.rear = True
        s.hits = np.array([[0.342, 0.0]])
        self.assertIsNone(margin_recovery(s, target))

    def test_ambiguous_requery(self):
        from person53 import Target
        from types import SimpleNamespace

        target = Target(settings(), "test", client=object())
        target.auto57 = True
        target.lock.status = "AMBIGUOUS"
        one = [SimpleNamespace(tid=3)]
        for k in range(1, 6):
            ppl = one * 2 if k <= 2 else one
            target.refresh57(dict(task=1, seq=k), ppl, len(ppl))
            self.assertEqual(target.lock.status, "AMBIGUOUS" if k < 5 else "WAIT")
        self.assertIsNone(target.lock.tid)
        target.lock.status = "AMBIGUOUS"
        for k in range(6, 12):
            target.refresh57(dict(task=1, seq=k), one, 1)
        self.assertEqual(target.lock.status, "AMBIGUOUS")
        for k in range(12, 15):
            target.refresh57(dict(task=1, seq=k), [], 0)
        self.assertEqual(target.lock.status, "WAIT")
        target.lock.status = "NO_MATCH"
        target.next_view57 = True
        target.refresh57(dict(task=1, seq=15), [], 0)
        self.assertEqual(target.lock.status, "WAIT")

    def test_initial_scan(self):
        for i in range(1, 13):
            p = self.plan(i)
        self.assertEqual(p["why"], "SCAN57", p)
        self.assertTrue(verified(p, auto_search=True))
        self.assertFalse(verified(p))
        self.assertTrue(verified(dict(p, goal=1.7, close24=False), auto_search=True))
        self.assertFalse(verified(dict(p, goal=1.7, close24=True), auto_search=True))
        for delta in (
            dict(cmd=[0.1, 0.0, 0.0]),
            dict(track=1),
            dict(task=2),
            dict(stamp=37),
            dict(goal=0.1),
        ):
            self.assertFalse(verified(dict(p, **delta), auto_search=True))
        self.assertFalse(self.plan(13, task=2)["valid"])
        self.assertFalse(self.plan(20, state="ASKING", task=2)["valid"])
        self.assertFalse(self.plan(21, state="PAUSED", task=2)["valid"])

    def test_wrapped_circle(self):
        search = self.search
        s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool))
        k = 0
        for i in range(430):
            r, g = scanframe(i + 1, math.remainder(2.9 + k * 0.018, math.tau))
            a = search.inspect57(r, g, s)
            if a:
                k += 1
        self.assertTrue(search.done)
        self.assertAlmostEqual(search.progress, math.tau, delta=0.03)

    def test_search_guard_cancel(self):
        h = self.h
        g = h.guard
        g.scan_enabled = True
        for k in range(1, 24):
            h.t += 0.1
            p = self.plan(k)
            g.state(sample(h.t))
            if h.t - g.service.checked > 0.7:
                g.service.refresh("follow")
            g.view(p)
            g.auto_start(lambda: None, lambda: False)
            g.tick()
        self.assertGreater(g.moves, 0, h.events)
        self.assertEqual(g.translations, 0)
        g.stop("OPERATOR")
        self.assertIsNone(g.auto_task)
        self.assertFalse(g.accepts(p))
        g.new_task(2)
        self.assertFalse(g.accepts(p))

    def test_search_handoff(self):
        h = self.h
        g = h.guard
        g.scan_enabled = True
        h.send(12)
        heading = 0.0
        for k in range(13, 39):
            h.seq = k
            h.t += 0.1
            heading += 0.1 * g.last[2]
            p = self.plan(k, heading, state="LOST")
            feedback = sample(h.t)
            feedback["heading"] = heading
            g.state(feedback)
            if h.t - g.service.checked > 0.7:
                g.service.refresh("follow")
            g.view(p)
            g.auto_start(lambda: None, lambda: False)
            g.tick()
        self.assertTrue(g.active, h.events)
        self.assertEqual(g.session, (1, None))
        self.assertTrue(g.last[2])
        h.send(17)
        self.assertTrue(g.active, h.events)
        self.assertGreater(g.last[0], 0)

    def test_strip(self):
        r, m = scanframe(5)
        m.diag["plane"] = [0, 0, -0.4]
        raw = np.array([[-0.55, 0, -0.4]])
        self.assertTrue(observe(m, raw)["rear"]["clear"])
        raw[0, 2] = 0
        self.assertFalse(observe(m, raw)["rear"]["clear"])
        self.assertFalse(observe(m, raw)["front"]["clear"])

    def test_rear_not_forward(self):
        from recovery57 import yaw_path

        known = np.ones((N, N), bool)
        known[M - 6, M - 5] = False
        s = Scene(np.zeros_like(known), known)
        r, g = scanframe(1)
        r["path"]["map47"]["rear"] = [[-6, -5]]
        a = yaw_path(s, 0.32)
        self.assertEqual(sweep(s, a, True), "CLEAR")
        integrate(s, r)
        self.assertEqual(sweep(s, a, True), "CLEAR")
        self.assertFalse(s.rear)
        s.hits = np.array([[-0.3, -0.25]])
        self.assertEqual(sweep(s, a, True), "COLLISION")

    def test_prior_soft(self):
        r, m = scanframe(1)
        s = Scene(np.zeros((N, N), bool), np.zeros((N, N), bool))
        old = s.cost.copy()
        r["place57"] = dict(epoch=1, walls=[[10, 1]], floor=[[-8, 0]])
        integrate(s, r)
        self.assertGreater(s.cost[M + 10, M + 1], old[M + 10, M + 1])
        self.assertLess(s.cost[M - 8, M], old[M - 8, M])
        self.assertFalse(s.known.any())

    def test_full_relink(self):
        v = t.VisualTests()
        v.setUp()
        self.addCleanup(v.doCleanups)
        v.t.lock.anchor = np.array([0.53, math.sqrt(1 - 0.53**2)])
        v.t.lock.recent = np.array([0.927, math.sqrt(1 - 0.927**2)])
        v.t.lock.status = "LOST"
        with patch("person53.estimate", return_value=(v.metric.copy(), None, None)):
            for k in range(29, 32):
                p = v.person(309)
                p.tid = 17
                row = dict(task=1, seq=k, t_s=k * 0.1)
                v.t.update(row, v.image, v.v, [p], np.empty((0, 3)), k * 0.1)
            self.assertEqual(row["state"], "REBOUND", row)
            self.assertEqual(row["target_id"], 17)

    def test_refuse_rival(self):
        p = dict(
            id=17,
            combined_cos=0.75,
            recent_cos=0.92,
            anchor_cos=0.53,
            gate="ELIGIBLE",
            confidence=0.87,
            box=[1287, 122, 1563, 660],
        )
        r = dict(identity=dict(candidates=[p, dict(p, id=3)]), detector_count=2)
        self.assertIsNone(plausible(r, [1210, 127, 1577, 673], settings()["target"]))

    def test_catalogue(self):
        from place47 import atomic

        with tempfile.TemporaryDirectory() as out:
            folder = Path(out) / "as2_nav56" / "lab"
            folder.mkdir(parents=True)
            rng = np.random.default_rng(12)
            features = np.unique(rng.integers(-26, 27, size=(300, 2)), axis=0)
            features = features[(features[:, 0] < -10) & (features[:, 1] < 15)]
            features = np.vstack([features, features[:, ::-1] * -1])
            p = np.zeros((len(features), 5), np.int32)
            p[:, :2] = features
            p[:, 3] = 5
            atomic(folder / "current.npz", p)
            c = Catalogue(out, None, "run")
            _, g = scanframe(1)
            g.floor[:] = False
            g.place_features = features
            for i in range(31):
                c.add(g)
            self.assertEqual(c.status, "ALIGNED", c.status)
            self.assertTrue(c.hints(g)["walls"])
            c.finish()
            self.assertTrue((Path(out) / "as2_shared" / "lab" / "current.npz").exists())

    def test_guard_full_circle(self):
        h = self.h
        g = h.guard
        g.scan_enabled = True
        yaw = 0.0
        for k in range(1, 450):
            h.t += 0.1
            yaw += g.last[2] * 0.1
            w = math.remainder(yaw, math.tau)
            p = self.plan(k, w)
            f = sample(h.t, w=g.last[2])
            f["heading"] = w
            g.state(f)
            if h.t - g.service.checked > 0.7:
                g.service.refresh("follow")
            g.view(p)
            g.auto_start(lambda: None, lambda: False)
            g.tick()
        self.assertIsNone(g.fault)
        self.assertEqual(g.auto_task, 1)
        self.assertAlmostEqual(yaw, math.tau, delta=0.04)
        self.assertFalse(g.need_stop)

    def test_viewpoint(self):
        h = self.h
        g = h.guard
        g.scan_enabled = True
        self.search.step = True
        clear = dict(front=dict(clear=True, max_gap=0.05, points=176))
        self.plan(1)
        self.search.extent = [0.0, math.tau]
        p = self.plan(10, strips57=clear)
        self.assertFalse(p["valid"])
        p = self.plan(11, strips57=clear)
        self.assertEqual(p.get("why"), "VIEWPOINT57", p)
        self.assertTrue(verified(p, auto_search=True))
        self.assertFalse(g.accepts(p))
        g.step57 = True
        self.assertTrue(g.accepts(p))
        self.assertFalse(self.plan(12, strips57={})["valid"])

    def test_back_contract(self):
        from sim50 import grid as gt, SCENES
        from follow17 import MID

        h = self.h
        cells = (np.argwhere(gt(SCENES["back"][0], np.zeros(3))) - M).tolist()
        for i in range(1, 4):
            r, g = scanframe(i)
            r.update(make_row(i, d=2.55, px=0))
            g.occupied[tuple((np.array(cells) + MID).T)] = True
            g.diag["evidence19"].update(
                confirmed=cells,
                clusters=[
                    dict(
                        decision="CONFIRMED",
                        points=1000,
                        count=10,
                        cells=cells,
                        centre_mm=[550, 0, 380],
                        kind42="BULK",
                        sign=1,
                    )
                ],
            )
            r.update(
                path=dict(g.diag, twist=g.twist),
                strips57=dict(rear=dict(clear=i < 3, max_gap=0.05, points=55)),
                back57=True,
                map17=dict(
                    floor=(np.argwhere(g.floor) - MID).tolist(),
                    occ=cells,
                    weak=[],
                    drops=[],
                ),
            )
            p = h.controller.step(r, g)
            p["t"] = i * 0.1
            if i == 2:
                self.assertEqual(p["why"], "BACKUP57")
                self.assertFalse(h.guard.accepts(p))
                h.guard.reverse57 = True
                self.assertTrue(h.guard.accepts(p))
                bad = copy.deepcopy(p)
                bad["proof57"]["strip"]["clear"] = False
                self.assertFalse(h.guard.accepts(bad))
            if i == 3:
                self.assertFalse(p["valid"])
                self.assertEqual(p["cmd"], [0.0, 0.0, 0.0])
                self.assertEqual(r["rear58"]["reason"], "NO_DIRECT_REAR")
                self.assertFalse(h.guard.accepts(p))

    def test_sensor_invalidation(self):
        for k in range(1, 10):
            self.plan(k)
        r, m = scanframe(10)
        m.diag["registered"] = False
        self.assertFalse(self.h.controller.step(r, m, search=self.search)["valid"])

    def test_visible_recheck(self):
        for k in range(1, 11):
            r, m = scanframe(k, state="REVIEW")
            r["identity"]["candidates"] = [
                dict(id=1, gate="ELIGIBLE", box=[20, 0, 370, 650], recent_cos=0.9)
            ]
            r["identity"]["prior_id"] = 1
            p = self.h.controller.step(r, m, search=self.search)
        self.assertEqual(p["cmd"], [0.0, 0.0, 0.20])
        self.assertIsNone(p["track"])

    def test_first_obstacle(self):
        for k in range(1, 11):
            r, m = scanframe(k)
            m.occupied[len(m.occupied) // 2 + 8, len(m.occupied) // 2] = True
            m.diag["evidence19"].update(
                confirmed=[[8, 0]],
                clusters=[
                    dict(
                        decision="CONFIRMED",
                        points=120,
                        count=10,
                        cells=[[8, 0]],
                        centre_mm=[400, 0, 300],
                        kind42="BULK",
                        sign=1,
                    )
                ],
            )
            p = self.h.controller.step(r, m, search=self.search)
        self.assertFalse(p["valid"])

    def test_no_turn_feedback(self):
        h = self.h
        g = h.guard
        g.scan_enabled = True
        for k in range(1, 38):
            h.t += 0.1
            p = self.plan(k)
            g.state(sample(h.t))
            if h.t - g.service.checked > 0.7:
                g.service.refresh("follow")
            g.view(p)
            g.auto_start(lambda: None, lambda: False)
            g.tick()
            if g.fault:
                break
        self.assertEqual(g.fault, "NO_TURN_FEEDBACK")
        self.assertIsNone(g.auto_task)


if __name__ == "__main__":
    unittest.main(verbosity=2)
