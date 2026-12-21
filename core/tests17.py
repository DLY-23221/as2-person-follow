"""CPU only. No live client, robot, API calls, weights or Internet required."""

import json, struct, io, tempfile, unittest
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch, Mock
import numpy as np
import cv2
from path6 import TL32, ROT32, N, MID, indices
from stability68 import PLANE
from person6 import settings
from drive6 import verified, Guard
from service54 import Service
from checks6 import make_row, MockClient, check_identity
from follow17 import Follow, Map, Perception, StateHistory
from core16 import separate, before_motion, FixedSupport
from sport6 import unpack


def packet(points, times, seconds=50, be=False, v2=False, missing=False):
    data = bytearray(b"\0\7\0\0" if v2 else b"\0\1\0\0")

    def u(x):
        data.extend(b"\0" * (-len(data) % 4))
        data.extend(struct.pack("<I", x))

    def string(s):
        u(len(s) + 1)
        data.extend(s.encode() + b"\0")

    u(seconds)
    u(0)
    string("hesai_lidar")
    u(1)
    u(len(points))
    if v2:
        u(0)
        pos = len(data)
    cols = [
        ("x", 0, 7),
        ("y", 4, 7),
        ("z", 8, 7),
        ("intensity", 12, 7),
        ("ring", 16, 4),
        ("timestamp", 18, 8),
    ]
    if missing:
        cols.pop()
    u(len(cols))
    for name, off, kind in cols:
        string(name)
        u(off)
        data.append(kind)
        u(1)
    if v2:
        struct.pack_into("<I", data, pos - 4, len(data) - pos)
    data.append(int(be))
    u(26)
    dtype = np.dtype([("xyz", "f4", (3,)), ("i", "f4"), ("ring", "u2"), ("t", "f8")]).newbyteorder(
        ">" if be else "<"
    )
    rec = np.zeros(len(points), dtype=dtype)
    rec["xyz"] = (points - TL32) @ ROT32.T
    rec["t"] = times
    payload = rec.tobytes() + b"\0" * 4
    u(len(payload))
    u(len(payload))
    data.extend(payload)
    data.append(1)
    return bytes(data)


def world(*points, twist=(0.0, 0.0, 0.0)):
    blank = np.zeros((N, N), bool)
    g = Map(~blank, blank.copy(), twist, {"registered": True}, blank.copy(), blank.copy())
    for x, y in points:
        g.occupied[indices(x, y)] = True
    return g


def sample(now, speed=0.0, w=0.0):
    imu = SimpleNamespace(gyroscope=[0, 0, w], rpy=[0, 0, 0], quaternion=[1, 0, 0, 0])
    return unpack(
        SimpleNamespace(
            imu_state=imu, mode=3, error_code=0, velocity=[speed, 0, 0], yaw_speed=w, position=[0, 0, 0]
        ),
        now,
        round(now * 1e9),
    )


def fixture():
    from returns14 import regions, fixed_height

    with np.load(Path(__file__).with_name("reference17.npz"), allow_pickle=False) as d:
        p = d["bank_a"] / 2000.0
    h = fixed_height(p)
    anchor = (p[:, 0] > 0.36) & (abs(p[:, 1]) < 0.1) & (h > 0.24) & regions(p)[0]
    x, y = np.meshgrid(np.arange(-0.68, 2.34, 0.04), np.arange(-1.85, 1.8, 0.04))
    z = x * PLANE[0] + y * PLANE[1] + PLANE[2]
    return np.vstack([p[anchor][::7], np.c_[x.ravel(), y.ravel(), z.ravel()]])


class Rules(unittest.TestCase):
    def setUp(self):
        self.pl = Follow(settings(), 1.8)

    def step(self, g, px=0, dist=3.0, seq=1):
        p = self.pl.step(make_row(seq, d=dist, px=px), g)
        self.assertEqual(p["valid"], verified(dict(p, t=1.0)))
        return p

    def test_off_path(self):
        p = self.step(world((0.2, 0.45)))
        self.assertTrue(0 < p["cmd"][0] <= 0.30)
        self.assertEqual(p["cmd"][1:], [0.0, 0.0])

    def test_front_and_measured(self):
        for g in [world((0.45, 0)), world((0.85, 0)), world((-0.45, 0), twist=(-0.16, 0, 0))]:
            p = self.step(g)
            self.assertEqual(p["why"], "TRAJECTORY_BLOCKED")
            self.assertFalse(any(p["cmd"]))

    def test_steering(self):
        for sign in (1, -1):
            p = self.step(world(), px=sign * 105)
            self.assertTrue(p["cmd"][2] * sign > 0 and p["cmd"][0] > 0)
            self.assertLessEqual(abs(p["cmd"][2]), 0.20)
            p = self.step(world(), px=sign * 105, dist=1.81)
            self.assertTrue(p["cmd"][2] * sign > 0 and p["cmd"][0] == 0)

    def test_distance(self):
        self.assertEqual(self.step(world(), dist=1.78)["why"], "AT_DISTANCE")
        self.assertEqual(self.step(world(), dist=1.0)["why"], "PERSON_CLOSE")

    def test_missing(self):
        self.assertEqual(self.step(None)["why"], "NO_SCAN")
        g = world()
        g.floor[:] = False
        self.assertEqual(self.step(g)["why"], "UNKNOWN_GROUND")
        g.diag["registered"] = False
        self.assertEqual(self.step(g)["why"], "SELF_REF_UNCERTAIN")

    def test_no_reuse(self):
        p = self.step(world())
        self.assertTrue(verified(dict(p, t=1.0)))
        self.assertFalse(verified(dict(p, t=1.0, cmd=[0.1, 0.0, 0.0])))
        self.assertFalse(verified(dict(p, t=1.0, checked=None)))
        r = make_row(2)
        r["identity_check"] = "REID_AMBIGUOUS"
        self.assertFalse(any(self.pl.step(r, world())["cmd"]))

    def test_identity(self):
        check_identity(settings())

    def test_drop(self):
        x = np.array([[0.4, 0, -0.15], [0.4, 0, 0.1], [0.4, 0, 0.12]])

        def run(x):
            pos = x[:, 2] > 0
            return separate(*indices(x[:, 0], x[:, 1]), x, pos, ~pos, np.zeros(len(x), bool))

        up, down, weak = run(x)
        self.assertTrue(weak.any() and not up.any() and not down.any())
        self.assertFalse(run(np.vstack([x, x, x]))[1].any())
        self.assertTrue(run(np.array([[0.4, y, -0.12] for y in (0, 0.02, -0.02)]))[1].any())


class GuardRun(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.seq = 0
        self.client = MockClient()
        self.log = []
        self.guard = Guard(self.client, self.log.append, lambda: self.now)
        self.guard.service = Service(self.guard, {}, True, lambda: self.now)
        self.pl = Follow(settings(), 1.8)

    def frame(self, g, tid=1, px=60):
        self.now += 0.10
        self.seq += 1
        self.guard.state(sample(self.now))
        p = self.pl.step(make_row(self.seq, tid=tid, px=px), g)
        p["t"] = self.now - 0.05
        self.guard.view(p)
        self.guard.tick()

    def begin(self):
        for _ in range(8):
            self.frame(world())
        self.assertFalse(self.client.commands)
        self.assertEqual(self.guard.reason(), "READY")
        msg = dict(task=1, track=1, seq=self.seq, t=self.now)
        for m in [dict(msg, seq=1), msg]:
            self.guard.start(m, lambda: None, lambda: False)
            self.assertFalse(self.client.commands)
        self.frame(world())
        self.assertEqual(len(self.client.commands), 1)

    def test_stop(self):
        self.begin()
        self.frame(world((0.5, 0)), px=0)
        self.assertEqual(self.client.stops, 1)
        self.assertFalse(any(self.guard.last))

    def test_target_change(self):
        self.begin()
        self.frame(world(), tid=2)
        self.assertFalse(self.guard.active)
        self.assertEqual(self.client.stops, 1)

    def test_watchdog(self):
        self.begin()
        self.now += 0.3
        self.guard.tick()
        self.assertFalse(self.guard.active)
        self.assertEqual(self.client.stops, 1)

    def test_operator(self):
        self.begin()
        self.guard.stop("OPERATOR")
        self.frame(world())
        self.assertFalse(self.guard.active)
        self.assertEqual(self.client.stops, 1)

    def early(self):
        for _ in range(6):
            self.frame(world((0.4, 0)))
        self.assertFalse(self.guard.can_start())
        self.frame(world())
        self.assertEqual(self.guard.reason(), "STABILIZING")
        self.assertTrue(self.guard.can_start())
        msg = dict(task=1, track=1, seq=self.seq, t=self.now)
        self.guard.start(msg, lambda: None, lambda: False)
        self.assertEqual(self.guard.reason(), "STARTING")
        self.assertFalse(self.client.commands)

    def test_start_on_first_clear(self):
        self.early()
        self.frame(world())
        self.assertFalse(self.client.commands)
        self.frame(world())
        self.assertEqual(len(self.client.commands), 1)

    def test_early_cancel_on_block(self):
        self.early()
        self.frame(world((0.35, 0.10)))
        for _ in range(5):
            self.frame(world())
        self.assertFalse(self.guard.active or self.client.commands)

    def test_early_cancel_on_change_and_gap(self):
        self.early()
        self.frame(world(), tid=2)
        self.assertFalse(self.guard.active or self.client.commands)
        self.setUp()
        self.early()
        self.seq += 1
        self.frame(world())
        self.assertFalse(self.guard.active or self.client.commands)

    def test_early_cancel_operator(self):
        self.early()
        self.guard.stop("OPERATOR")
        for _ in range(4):
            self.frame(world())
        self.assertFalse(self.guard.active or self.client.commands)

    def test_early_cancel_on_gear(self):
        self.early()
        self.client.level = 1
        self.guard.service.refresh("test")
        self.frame(world())
        self.assertFalse(self.guard.active or self.client.commands)

    def test_reject_blocked_start_not_delayed(self):
        for _ in range(8):
            self.frame(world((0.35, 0.05)))
        msg = dict(task=1, track=1, seq=self.seq, t=self.now)
        self.guard.start(msg, lambda: None, lambda: False)
        for _ in range(4):
            self.frame(world())
        self.assertEqual(self.log[-1]["event"], "REJECT")
        self.assertFalse(self.guard.active or self.client.commands)

    def test_ready_next_frame_blocked(self):
        for _ in range(8):
            self.frame(world())
        msg = dict(task=1, track=1, seq=self.seq, t=self.now)
        self.guard.start(msg, lambda: None, lambda: False)
        self.frame(world((0.35, 0.05)))
        self.assertFalse(self.guard.active or self.client.commands)

    def test_start_timeout(self):
        self.early()
        self.guard.start_deadline = self.now + 0.05
        self.frame(world())
        self.assertFalse(self.guard.active or self.client.commands)


class Boundary(unittest.TestCase):
    def test_straight(self):
        from follow17 import SIDE, PROBE, FRONT, LIMIT
        from sweep16 import plan

        self.assertAlmostEqual(FRONT, 0.96)
        self.assertAlmostEqual(SIDE, 0.21)
        for x, y, status in [
            (0.35, 0.1, "TRAJECTORY_BLOCKED"),
            (0.95, 0.20, "TRAJECTORY_BLOCKED"),
            (0.95, 0.25, "CLEAR"),
            (1.0, 0, "CLEAR"),
            (0.50, 0.3, "CLEAR"),
        ]:
            g = world((x, y))
            self.assertEqual(status, plan(g.occupied, g.floor, [0.12, 0, 0], LIMIT, PROBE)["status"])
        r = make_row()
        Follow(settings(), 1.8).step(r, world((0.35, 0.1)))
        self.assertEqual(r["sweep17"]["hit_xy_m"], [0.35, 0.1])
        self.assertTrue(r["sweep17"]["at_origin"])

    def test_ui_rejects_explicitly(self):
        from ui6 import Window, allowed

        w = Window.__new__(Window)
        w.mode = "follow"
        w.allowed = allowed(dict(active=False, why="TRAJECTORY_BLOCKED"), w.mode)
        w.seen = dict(task=1, track=1, t=1.0)
        w.handle = Mock()
        w.invoke("start")
        w.handle.assert_called_once_with("start", None)
        w.handle.reset_mock()
        s = dict(active=False, why="STABILIZING", can_start=True)
        w.allowed = allowed(s, w.mode)
        self.assertNotIn("start", allowed(s, "observe"))
        with patch("time.monotonic", return_value=1.12):
            w.invoke("start")
        w.handle.assert_called_once_with("start", dict(task=1, track=1, t=1.0))

    def test_panel_checks_freshness(self):
        from panel6 import Panel

        p = Panel.__new__(Panel)
        p.mode = "follow"
        p.seq = 8
        p.screen = dict(active=False, why="STABILIZING", can_start=True, seq=8, t=1.1)
        p.displayed = dict(seq=8, task=1, track=1, t=1.0)
        p.receive = Mock()
        p.send = Mock()
        with patch("sys.stdin.isatty", return_value=True), patch("time.monotonic", return_value=1.15):
            self.assertFalse(p.click("start", dict(p.displayed, track=2)))
            p.screen["can_start"] = False
            self.assertFalse(p.click("start", p.displayed))
            p.screen["can_start"] = True
            self.assertTrue(p.click("start", p.displayed))
            self.assertFalse(p.click("start", p.displayed))
            p.send.assert_called_once_with("start", task=1, track=1, seq=8, t=1.15)

    def run_edge(self, other=(), gap=False, bad=False):
        from path6 import MID
        from core16 import process
        from follow17 import RecordedBank
        from returns14 import fixed_height

        # Measured R6.16 positions on an artificial floor, not a full scan.
        edge = np.array(
            [
                [0.367, 0.102, -0.237],
                [0.367, 0.104, -0.236],
                [0.365, 0.094, -0.236],
                [0.366, 0.100, -0.238],
                [0.366, 0.097, -0.239],
                [0.367, 0.106, -0.236],
                [0.365, 0.092, -0.236],
            ]
        )
        bank = RecordedBank()
        f = fixture()
        f = f[(fixed_height(f) > 0.24) & bank.match(f)]
        x, y = np.meshgrid(np.arange(-10, 41) * 0.05, np.arange(-25, 26) * 0.05)
        ok = ~((np.abs(x) < 0.60) & (np.abs(y - 0.1) < 0.024))
        if gap:
            ok &= ~((np.abs(x - 0.45) < 0.024) & (np.abs(y - 0.05) < 0.024))
        x, y = x[ok], y[ok]
        x[(x > 0.34) & (x < 0.36)] = 0.366
        plane = PLANE.copy()
        plane[2] -= 0.005
        floor = np.c_[x, y, x * plane[0] + y * plane[1] + plane[2]]
        raw = np.vstack([f, floor, edge, np.asarray(other).reshape(-1, 3)])
        supp = FixedSupport()
        if bad:
            supp.match = lambda p: np.zeros(len(p), bool)
        with patch("core16.deskew", side_effect=lambda a, *_: (a, 0.0, np.zeros(3))):
            ground, occ, down, sp, diag, _ = process(
                raw,
                np.zeros(len(raw)),
                [],
                None,
                {"t": 2.0},
                (np.zeros(3), plane),
                bank,
                supp,
                0.10,
                audit18=True,
                positive_min=0.075,  # R6.17 rim-filter regression at its original threshold
            )
        json.dumps(diag, allow_nan=False)
        return Map(ground, occ, (0.0, 0.0, 0.0), diag, sp, down)

    def test_edge_replay(self):
        g = self.run_edge()
        self.assertEqual(g.diag["rim_delta"], [[7, 2]])
        self.assertEqual(g.diag["rim_removed"], 7)
        self.assertEqual(len(g.diag["near18"]), 7)
        r = make_row()
        p = Follow(settings(), 1.8).step(r, g)
        self.assertGreater(p["cmd"][0], 0)
        self.assertEqual(r["sweep17"]["blocked_before_rim"], "command")

    def test_no_blanket_filter(self):
        for kw in [
            dict(other=[[0.367, 0.102, -0.164]]),
            dict(other=[[0.368, 0.10, -0.50]]),
            dict(gap=True),
            dict(bad=True),
        ]:
            g = self.run_edge(**kw)
            self.assertFalse(g.diag["rim_removed"])
            self.assertTrue(g.occupied[indices(0.35, 0.10)])
            self.assertFalse(Follow(settings(), 1.8).step(make_row(), g)["valid"])

    def test_injected_obstacles(self):
        for x in (0.37, 0.45, 0.8):
            for z in (-0.20, -0.48):
                g = self.run_edge(other=[[x, y, z] for y in (0.08, 0.10, 0.12)])
                self.assertEqual(
                    Follow(settings(), 1.8).step(make_row(), g)["why"], "TRAJECTORY_BLOCKED"
                )


class LiveData(unittest.TestCase):
    def test_raw(self):
        pts = fixture()
        buf = packet(pts, np.linspace(-0.10, 0, len(pts)))
        with tempfile.TemporaryDirectory() as tmp, patch("time.monotonic") as clock:
            out = Path(tmp)
            proc = Perception(out)
            with (out / "sport_state.jsonl").open("w") as log:
                for i in range(10):
                    t = 20 + i * 0.10
                    clock.return_value = t + 0.04
                    for k in range(-23 if i == 0 else -1, 4, 2):
                        print(json.dumps(sample(t + 0.01 * k)), file=log)
                    log.flush()
                    try:
                        m = proc.frame(buf, 50000000000, t, [])
                    except ValueError as e:
                        self.assertEqual(str(e), "WAIT_STILL_REF")
                        self.assertLess(i, 9)
                self.assertTrue(m.diag["registered"])
                self.assertEqual(m.diag["raw"], m.diag["deskewed"] + m.diag["pre_removed"])
                self.assertGreater(m.diag["head"], 120)

    def test_crossover(self):
        class Fake:
            def match(self, p):
                return np.ones(len(p), bool)

            def excessive(self, p):
                return np.array([], int)

        p = np.vstack([fixture(), [[0.7, 0, PLANE[0] * 0.7 + PLANE[2] + 0.068]]])
        own, hint, _, _ = before_motion(p, np.zeros(len(p)), 1.0, [], Fake(), FixedSupport())
        self.assertTrue(hint[-1] and not own[-1])
        with patch("core16.overlap", return_value=np.ones(len(p), bool)):
            own, hint, _, _ = before_motion(p, np.zeros(len(p)), 1.0, [], Fake(), FixedSupport())
        self.assertFalse(hint.any() or own.any())

    def test_missing_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = StateHistory(Path(tmp) / "no.file")
            with self.assertRaisesRegex(ValueError, "WAIT_STATE_SYNC"):
                s.sample(0.0)


def check():
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__("tests17"))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests22")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests23")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests24")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests25")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests26")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests27")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests28")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests29")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests30")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests31")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests32")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests33")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests34")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests35")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests36")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests37")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests38")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests39")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests40")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests41")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests42")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests43")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests44")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests45")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests46")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests47")))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(__import__("tests48")))
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


class Flow(unittest.TestCase):
    def test_identical_plan_separate_authority(self):
        self.simulate(False)

    def test_search43_preview_live(self):
        self.simulate(True)

    def simulate(self,search):
        import run
        import follow.selection as selector
        from follow.vision import Person
        from person6 import Target

        cfg = settings()
        im = np.zeros((1080, 1920, 3), np.uint8)
        buf = cv2.imencode(".jpg", im)[1].tobytes()
        p = Person(1, (890, 120, 1030, 610), 0.95, np.array([1.0, 0.0]), np.ones((1080, 1920), bool))
        measured = dict(
            status="OK",
            range_m=3.0,
            x_m=3.0,
            y_m=0.0,
            bearing_deg=0.0,
            support=90,
            xy_disagreement_m=0.01,
        )
        for live in (False, True):
            detector = Mock(return_value=[p])
            detector.n_detected = 1
            detector.overlap_review = None
            detector.segments = []
            pick = Mock()
            pick.choose.return_value = ("select", 1)
            target = Target(cfg, "跟随穿灰色上衣的人", pick)
            a = SimpleNamespace(
                live=live,
                auto_follow=search and live,
                auto_search=search,
                mode="follow" if live else "observe",
                distance=1.8,
                show=False,
                command="跟随穿灰色上衣的人",
            )
            panel = Mock()
            panel.push.return_value = {"why": "READY" if live else "PREVIEW_ONLY", "active": False}
            trace = io.StringIO()
            original = selector.dispatch
            with (
                redirect_stdout(io.StringIO()),
                tempfile.TemporaryDirectory() as tmp,
                patch("time.monotonic") as clock,
                patch("follow.selection.dispatch", side_effect=lambda f, _: original(f, False)),
                patch("person6.estimate", return_value=(measured, None, None)),
                patch.object(run, "latest") as pair,
                patch.object(run, "xyz", return_value=np.zeros((9, 3))),
            ):
                tap = run.Tap(a, cfg, detector, target, panel, trace, Path(tmp))
                tap.input = Mock()
                tap.perception.frame = Mock(return_value=world((0.2, 0.45)))
                for i in range(1, 9):
                    now = 10 + i * 0.1
                    clock.return_value = now + 0.05
                    pair.return_value = (i, now + 0.02, now, 10000 + i, buf, b"")
                    tap.poll(None, 10, 12)
                row = json.loads(trace.getvalue().splitlines()[-1])
                self.assertEqual(row["target_id"], 1)
                self.assertEqual(row["follow6"]["why"], "APPROACH")
                self.assertEqual(pick.choose.call_count, 1)
                data = panel.push.call_args.args[0]
                self.assertEqual(data["valid"], live)
                self.assertEqual(any(data["cmd"]), live)
                self.assertFalse(panel.click.called)
                hud = run.draw(im, [p], row, row["as2_feedback"], a.mode)
                self.assertEqual(run.draw_map(hud, row).shape, (720, 1280, 3))
                if search:
                    from tests43 import grid
                    detector.return_value=[]
                    detector.n_detected=0
                    m=grid()
                    m.diag["evidence19"].update(max_points=0,pending=[])
                    tap.perception.frame.return_value=m
                    for i in range(9,19):
                        now=10+i*.1
                        clock.return_value=now+.05
                        pair.return_value=(i,now+.02,now,10000+i,buf,b"")
                        tap.poll(None,10,12)
                    row=json.loads(trace.getvalue().splitlines()[-1])
                    self.assertEqual(row["follow6"]["why"],"SEARCH_LEFT")
                    self.assertIsNone(row["target_id"])
                    data=panel.push.call_args.args[0]
                    self.assertEqual(data["valid"],live)
                    self.assertEqual(data["cmd"][:2],[0.,0.])
                    self.assertEqual(bool(data["cmd"][2]),live)
                    hud=run.draw(im,[],row,row["as2_feedback"],a.mode)
                    self.assertEqual(run.draw_map(hud,row).shape,(720,1280,3))
                tap.action("stop")
                if search:
                    self.assertIsNone(tap.search.ref)
                panel.cancel.assert_called_once()
                self.assertEqual(target.lock.status, "PAUSED")


class VisualReview(unittest.TestCase):
    def test_visibility(self):
        from review18 import evidence

        row = {"sweep17": {"hits": [[7, 2]]}, "path": {"plane": PLANE.tolist()}}
        pts = np.array([[0.365, 0.1, -0.23, 0.08, 7, 2, 0], [0.80, 0.1, -0.15, 0.15, 16, 2, 0]])
        uv = evidence(row, pts, [])
        self.assertFalse(any(len(v) for v in uv))
        self.assertEqual(row["rgb18"]["state"], "OUTSIDE_PROJECTION")
        row["sweep17"]["hits"].append([16, 2])
        uv = evidence(row, pts, [])
        self.assertEqual(row["rgb18"]["state"], "PARTIAL_NO_MATCH")
        self.assertEqual(len(uv[0]), 1)
        uv = evidence(row, pts, [("person", np.ones((1080, 1920), bool))])
        self.assertEqual(row["rgb18"]["state"], "MASK_HIT")
        self.assertEqual(row["rgb18"]["labels"], {"person": 1})
        self.assertEqual(len(uv[1]), 1)
        json.dumps(row, allow_nan=False)

    def test_snapshots(self):
        from review18 import Snapshots
        from bundle6 import bundle
        import zipfile, os

        args = SimpleNamespace(save_images=True, live=True, mode="follow")
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"HOME": d}),
            redirect_stdout(io.StringIO()),
        ):
            out = Path(d) / "report"
            out.mkdir()
            with self.assertRaisesRegex(ValueError, "PREVIEW_ONLY"):
                Snapshots(args, out)
            args.live = False
            args.mode = "observe"
            snap = Snapshots(args, out)
            frame = np.zeros((200, 300, 3), np.uint8)
            for seq in range(40):
                snap.add(dict(seq=seq, t_s=seq * 2, target_id=1, follow6=dict(why="APPROACH")), frame)
            self.assertEqual(len(snap.files), 24)
            arc = bundle(Path(d), dict(images=snap.summary(), preview=True, mode="observe"), snap.files)
            with zipfile.ZipFile(arc) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len([i for i in z.namelist() if i.endswith(".jpg")]), 24)
                self.assertTrue(z.read("images/000000_review.jpg").startswith(b"\xff\xd8"))

    def test_rim_meter_clearance(self):
        from path6 import MID
        from follow17 import LIMIT
        from sweep16 import plan

        g = world((0.35, 0.05), (0.35, 0.10))
        for probe in [0.0, 0.30, 0.56]:
            result = plan(g.occupied, g.floor, [0.12, 0.0, 0.0], LIMIT, probe)
            self.assertEqual(result["first_step"], 0)
            self.assertEqual(result["status"], "TRAJECTORY_BLOCKED")


class TenScans(unittest.TestCase):
    def setUp(self):
        from evidence19 import Confirmation
        from follow17 import RecordedBank

        self.confirm = Confirmation()
        self.bank = RecordedBank()
        self.tw = (0.0, 0.0, 0.0)

    def scan(self, n, pts=None, bits=17, drop=False, extra=None):
        from follow17 import refine
        from path6 import MID

        if pts is None:
            pts = [[790, 0, 100], [805, 5, 108], [817, 2, 116]]
        g = world()
        pack = []
        for x, y, h in pts:
            i, j = int(round(x / 50)), int(round(y / 50))
            pos = [x, y, h - 300]
            pack.append(pos + pos + [h, h, i, j, bits])
            g.occupied[MID + i, MID + j] = True
            if drop:
                g.down[MID + i, MID + j] = True
        g.diag.update(
            anchor_match=0.999,
            imu_error=0.0,
            near18=pack,
            near18_total=len(pack),
            near18_truncated=False,
        )
        if extra:
            g.diag.update(extra)
        g.twist = self.tw
        refine(g, n * 0.1, self.confirm, self.bank, n)
        return g

    def test_9_then_10_then_11(self):
        pl = Follow(settings(), 1.8)
        for n in range(1, 12):
            g = self.scan(n)
            p = pl.step(make_row(n), g)
            hist = g.diag["evidence19"]
            self.assertEqual(hist["clusters"][0]["count"], min(10, n))
            self.assertEqual(bool(hist["confirmed"]), n >= 10)
            self.assertEqual(p["why"], "APPROACH" if n < 10 else "TRAJECTORY_BLOCKED")

    def test_missing_one_resets_all(self):
        for n in range(1, 10):
            self.scan(n)
        self.scan(10, [])
        g = self.scan(11)
        self.assertEqual(g.diag["evidence19"]["clusters"][0]["count"], 1)
        for n in range(12, 20):
            self.scan(n)
        self.assertFalse(self.scan(21).occupied.any())

    def test_clock_and_duplicate(self):
        from evidence19 import Streaks

        c = Streaks()
        pts = [np.array([800, 0, 120])]
        self.assertEqual(c.update(pts, 3, 1.0, self.tw), [1])
        self.assertEqual(c.update(pts, 3, 1.1, self.tw), [1])
        self.assertEqual(c.update(pts, 4, 1.5, self.tw), [1])
        self.assertEqual(c.update(pts, 5, 1.6, self.tw), [2])
        self.assertEqual(c.update(pts, 6, 1.4, self.tw), [1])

    def test_motion_and_one_to_one(self):
        from evidence19 import Streaks

        c = Streaks()
        for n in range(10):
            centre = np.array([900.0 - 12 * n, 5.0, 140.0])
            self.assertEqual(c.update([centre], n, 0.1 * n, (0.12, 0, 0)), [n + 1])
        self.assertEqual(sorted(c.update([centre, centre.copy()], 10, 1.0, (0.12, 0, 0))), [1, 10])

    def test_no_stitch(self):
        from evidence19 import Streaks

        c = Streaks()
        for n in range(20):
            q = np.array([780, 0, 110 if n % 2 else 400])
            self.assertEqual(c.update([q], n, n * 0.1, self.tw), [1])
        self.assertEqual(c.update([np.array([780, 110, 110])], 20, 2.0, self.tw), [1])

    def test_frame119_height(self):
        from evidence19 import groups

        p = np.array([[362, 48, -238], [370, 45, -237], [363, 50, 90], [363, 50, 90]])
        self.assertFalse(groups(p).any())
        self.assertFalse(
            self.scan(1, [[362, 48, 75], [370, 45, 77], [363, 50, 404], [363, 50, 404]]).occupied.any()
        )

    def test_column(self):
        from evidence19 import groups

        p = np.array([[400, 40, h] for h in range(75, 406, 30)])
        self.assertTrue(groups(p).any(axis=1).all())
        self.assertTrue(self.scan(1, p.tolist()).occupied.any())

    def test_emergency(self):
        self.assertTrue(self.scan(1, bits=21).occupied.any())
        self.assertTrue(self.scan(2, drop=True).occupied.any())
        self.assertTrue(self.scan(3, extra={"near18_truncated": True}).occupied.any())
        self.assertTrue(self.scan(4, extra={"registered": False}).occupied.any())
        self.assertTrue(self.scan(5, [[410, 0, 300], [425, 6, 310], [435, 8, 315]]).occupied.any())

    def test_mixed_support(self):
        from evidence19 import groups

        q = np.array([[800, 0, h] for h in (210, 210, 211, 400, 401, 402)])
        self.assertFalse(groups(q).any())

    def test_each_pointgroup_once(self):
        for i in range(1, 10):
            g = self.scan(i, [[790, 0, 100], [805, 5, 108], [817, 2, 116], [830, 4, 117]])
            self.assertFalse(g.occupied.any())
            self.assertEqual(len(g.diag["evidence19"]["clusters"]), 1)
        self.assertTrue(self.scan(10).occupied.any())

    def test_hardware_stamp_break_with_consecutive_host_frames(self):
        for i in range(1, 10):
            self.scan(i, extra={"scan_ns": i * 100_000_000})
        for i, ns in [(10, 900_000_000), (11, 1_100_000_000), (12, 980_000_000)]:
            g = self.scan(i, extra={"scan_ns": ns})
            hist = g.diag["evidence19"]
            self.assertTrue(hist["scan_break"])
            self.assertEqual(hist["clusters"][0]["count"], 1)
            self.assertFalse(g.occupied.any())

    def test_rotating_dog_tracks_fixed_group(self):
        from evidence19 import Streaks

        c = Streaks()
        for n in range(10):
            a = 0.014 * n
            centre = np.array([830.0 * np.cos(a), -830.0 * np.sin(a), 110.0])
            self.assertEqual(c.update([centre], n, 0.1 * n, (0.0, 0.0, 0.14)), [n + 1])

    def test_gradual_drift_does_not_chain(self):
        from evidence19 import Streaks

        c = Streaks()
        for n in range(20):
            q = np.array([800.0, 20.0 * n - 200.0, 100.0])
            self.assertLessEqual(c.update([q], n, 0.1 * n, self.tw)[0], 5)


class Assoc20(unittest.TestCase):
    def setUp(self):
        from evidence19 import Confirmation
        from follow17 import RecordedBank

        self.confirm = Confirmation()
        self.bank = RecordedBank()
        self.point = [787, -3, 199, 787, -3, 199, 498, 498, 16, 0, 21]
        self.plane = [0.034514, -0.00071, -0.32565]
        self.row = make_row(d=2.6086)
        self.row.update(
            box=[922, 134, 1076, 571],
            x_m=2.6085,
            y_m=-0.0283,
            bearing_deg=-0.621,
            xy_disagreement_m=0.038,
            support=1625,
        )
        for key in ("CAD_Z90", "X_TEST"):
            self.row[key] = dict(status="OK", support=1786, largest_fraction=0.98, range_m=2.61)
        self.mask = np.zeros((1080, 1920), np.bool_)
        self.mask[134:571, 922:1076] = True
        self.person = SimpleNamespace(tid=1, mask=self.mask)
        self.seg = [("person", self.mask)]

    def frame(self, i, p, tw=(0.0, 0.0, 0.0)):
        from follow17 import refine
        from association20 import association

        env = world(twist=tw)
        for q in p:
            env.occupied[MID + q[8], MID + q[9]] = True
        env.diag.update(
            near18=p,
            near18_total=len(p),
            near18_truncated=False,
            anchor_match=0.999,
            imu_error=0.0,
            scan_ns=i * 100000000,
            plane=self.plane,
        )
        association(env.diag, self.row, self.person, self.seg)
        return refine(env, i * 0.1, self.confirm, self.bank, i)

    def warm(self):
        for i in range(1, 4):
            self.frame(i, [])

    def test_271_and_repeated(self):
        self.warm()
        env = self.frame(4, [self.point])
        self.assertEqual(env.diag["assoc20"]["delta_m"], 1.8216)
        self.assertEqual(env.diag["assoc20"]["result"], "DEPTH_CONFLICT")
        self.assertFalse(env.occupied.any())
        self.assertTrue(self.frame(5, [self.point]).occupied.any())

    def test_no_history_or_moving(self):
        self.assertTrue(self.frame(1, [self.point]).occupied.any())
        for i in range(2, 5):
            self.frame(i, [])
        self.assertTrue(self.frame(5, [self.point], (0.09, 0.0, 0.0)).occupied.any())

    def test_second_person(self):
        self.warm()
        self.row["overlap_review"] = dict(raw=[dict(track_id=2, box=[980, 210, 1200, 800])])
        self.assertTrue(self.frame(4, [self.point]).occupied.any())

    def test_other_mask(self):
        self.warm()
        self.seg.append(("chair", self.mask))
        self.assertTrue(self.frame(4, [self.point]).occupied.any())

    def test_weak_depth(self):
        self.warm()
        self.row["CAD_Z90"]["range_m"] = 1.24
        self.assertTrue(self.frame(4, [self.point]).occupied.any())

    def test_same_range(self):
        self.warm()
        self.row.update(range_m=1.50, x_m=1.50, y_m=0.0, bearing_deg=0.0)
        for k in ("CAD_Z90", "X_TEST"):
            self.row[k]["range_m"] = 1.5
        self.assertTrue(self.frame(4, [self.point]).occupied.any())

    def test_real_near_points_foreground(self):
        self.warm()
        pts = [self.point]
        for dy in [13, 26, 39]:
            q = self.point.copy()
            q[4] += dy
            q[9] = round(q[4] / 50)
            q[-1] = 17
            pts.append(q)
        self.assertTrue(self.frame(4, pts).occupied.any())

    def test_low_weak_structures_wait_for_ten(self):
        patch = [[850, 10, 120], [839, 8, 125], [850, 0, 119], [854, -33, 120]]
        pts = [[x, y, h - 297, x, y, h - 297, h, h, 17, round(y / 50), 17] for x, y, h in patch]
        for i in range(1, 12):
            env = self.frame(i, pts)
            self.assertEqual(env.occupied.any(), i >= 10)

    def test_real_low_edge(self):
        from association20 import low_patch

        q = np.array([[800, y, 110] for y in [-20, 0, 20]])
        self.assertFalse(low_patch(q, q[:, 2], np.array([0.1, 0.4, 0.2]), [(16, 0)], world().floor, MID))


class Clock20(unittest.TestCase):
    @staticmethod
    def series(rate, other):
        from clock20 import Clock

        clk = Clock()
        for i in range(24):
            clk.add(8 + i * 0.1 * other, 10**9 + i * 10**8)
        states = [dict(t=8 + i * 0.05 * rate, source_ns=10**9 + i * 50000000) for i in range(48)]
        return clk, states

    def test_common_rate(self):
        c, f = self.series(1.02, 1.02)
        self.assertAlmostEqual(c.rate(f), 1.02)

    def test_independent_lag(self):
        c, f = self.series(1.02, 1)
        self.assertEqual(c.rate(f), 1.0)

    def test_timestamp_jump(self):
        c, f = self.series(1.02, 1.02)
        f[-1]["t"] += 0.05
        self.assertEqual(c.rate(f), 1.0)

    def test_lidar_skip(self):
        c, f = self.series(1.02, 1.02)
        c.add(10.55, 3500000000)
        self.assertEqual(c.rate(f), 1.0)

    def test_stale_state_still_fails(self):
        from motion612 import Timeline

        f = [sample(10 + i * 0.05) for i in range(48)]
        for q in f:
            q["gyro"] = q["gyro_vec"]
        f[-1]["t"] += 0.060
        tm = Timeline(f)
        with self.assertRaisesRegex(ValueError, "STATE_CLOCK"):
            tm.sample(tm.t[-1] - 0.01, np.array([-0.1, 0.0]))


class Rule21(unittest.TestCase):
    def setUp(self):
        from follow17 import RecordedBank
        from evidence19 import Confirmation

        self.bank = RecordedBank()
        self.confirm = Confirmation()

    def check_patch(self, i, support):
        from follow17 import refine

        env = world((0.8, 0.10))
        a, b = MID + 16, MID + 2
        # Include a case with the centre missing. Count cells, not returns.
        env.floor[a - 1 : a + 2, b - 1 : b + 2] = False
        for u, v in [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0), (1, 0), (-1, 0), (0, -1), (0, 1)][
            :support
        ]:
            env.floor[a + u, b + v] = True
        q = [
            [783, 119, 95],
            [780, 116, 96],
            [776, 114, 98],
            [783, 114, 93],
            [783, 112, 92],
            [785, 118, 135],
            [778, 115, 138],
            [782, 109, 115],
        ]
        p = [[x, y, z - 300, x, y, z - 300, z, z, 16, 2, 17] for x, y, z in q]
        env.diag.update(
            near18=p,
            near18_total=8,
            near18_truncated=False,
            anchor_match=0.999,
            imu_error=0.0,
            scan_ns=i * 100000000,
        )
        # Isolate the floor-count rule from camera calibration and reference files.
        with patch(
            "evidence19.distances",
            return_value=np.array([0.9, 1.08, 0.94, 0.89, 0.87, 0.19, 0.21, 0.14]),
        ):
            return refine(env, 0.1 * i, self.confirm, self.bank, i)

    def test_4_of_9(self):
        for n in range(4, 10):
            self.confirm.reset()
            g = self.check_patch(1, n)
            self.assertFalse(g.occupied.any())
            self.assertEqual(g.diag["evidence19"]["clusters"][0]["floor_cells"], [n])

    def test_3_of_9(self):
        g = self.check_patch(1, 3)
        self.assertTrue(g.occupied.any())
        self.assertEqual(g.diag["evidence19"]["immediate"][0][-1], "UNRESOLVED")

    def test_10_for_low_structure(self):
        for i in range(1, 12):
            g = self.check_patch(i, 4)
            self.assertEqual(bool(g.occupied.any()), i >= 10)
            self.assertEqual(
                g.diag["evidence19"]["clusters"][0]["decision"], "CONFIRMED" if i >= 10 else "PENDING"
            )

    def test_rotating_floor(self):
        from ground21 import GroundMemory

        hist = GroundMemory()
        env = world()
        env.floor[: MID + 3] = False
        env.floor[:, MID - 2] = False
        env.floor[:, MID + 2] = False
        env.diag["imu_error"] = 0.01
        env.supported = hist.sample(env, sample(1.0), 1.0, 1)
        pl = Follow(settings(), 1.8)
        row = make_row(px=-48)
        row["xy_disagreement_m"] = 0.18
        self.assertEqual(pl.step(row, env)["why"], "ALIGN_DEPTH")
        # Known direct rear collisions must still stop rotation.
        for flag in (True, False):
            env.down[MID - 8, MID + 5] = flag
            env.occupied[MID - 8, MID + 5] = True
            self.assertEqual(pl.step(row, env)["why"], "TRAJECTORY_BLOCKED")
        env.occupied[:] = False
        env.supported[:] = False
        self.assertEqual(pl.step(row, env)["why"], "UNKNOWN_GROUND")
        later = sample(1.1)
        later["heading"] = 0.18
        env.supported = hist.sample(env, later, 1.1, 2)
        self.assertEqual(pl.step(row, env)["why"], "UNKNOWN_GROUND")

    def test_transport_expiry(self):
        from ground21 import GroundMemory

        h = GroundMemory()
        for i in range(7):
            env = world()
            env.floor[:] = False
            env.floor[MID + 8 : MID + 12, MID - 5 : MID + 6] = True
            env.diag["imu_error"] = 0.01
            f = sample(1 + i * 0.1)
            if i < 2:
                env.floor[MID + 6, MID + 5] = True
            else:
                f["position"][0] = 0.05
            if i == 3:
                env.down[MID + 5, MID + 5] = True
            now = h.sample(env, f, 1 + i * 0.1, i)
            if i >= 2:
                self.assertEqual(bool(now[MID + 5, MID + 5]), i == 2)

    def test_worker_pair_identity(self):
        from concurrent.futures import ThreadPoolExecutor

        pts = fixture()
        buf = packet(pts, np.linspace(-0.1, 0, len(pts)))
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as pool:
            proc = Perception(Path(tmp))
            job = pool.submit(proc.prepare, buf, 50_000_000_000, 4)
            pack = job.result()
            with self.assertRaisesRegex(ValueError, "MIXED_SCAN"):
                proc.frame(buf, 50_000_000_000, 20.0, [], seq=5, ready=pack)
            raw, dt = pack[2:4]
            a = before_motion(raw, dt, 1.0, [], proc.bank, proc.fixed)
            b = before_motion(raw, dt, 1.0, [], proc.bank, proc.fixed, prepared=pack[5])
            for i in range(3):
                np.testing.assert_array_equal(a[i], b[i])
            self.assertEqual(a[3], b[3])


class Resume21(unittest.TestCase):
    def setUp(self):
        self.case = GuardRun()
        self.case.setUp()
        self.case.begin()
        self.c = self.case.guard

    def stale(self, reason="PROCESS_STALE", can=True):
        t = self.case
        t.now += 0.10
        t.seq += 1
        self.c.state(sample(t.now))
        p = t.pl.step(make_row(t.seq), world())
        p.update(t=t.now - 0.05, valid=False, why=reason, cmd=[0.0, 0.0, 0.0], resume_eligible=can)
        self.c.view(p)
        self.c.tick()

    def test_brief_recovery(self):
        for why in ["PROCESS_STALE", "UNKNOWN_GROUND"]:
            self.setUp()
            self.stale(why)
            self.assertEqual(self.case.client.stops, 1)
            self.assertTrue(self.c.active)
            self.assertFalse(any(self.c.last))
            for i in range(3):
                self.case.frame(world())
                self.assertFalse(any(self.c.last))
            for i in range(3):
                self.case.frame(world())
            self.assertTrue(self.c.active and any(self.c.last))
            self.assertEqual(sum(q["event"] == "RESUME" for q in self.case.log), 1)

    def test_long_pause(self):
        for i in range(13):
            self.stale()
        self.assertFalse(self.c.active)
        for i in range(5):
            self.case.frame(world())
        self.assertFalse(any(self.c.last))

    def test_cancel_and_loss(self):
        for why in ["operator", "id", "target", "feedback", "invalid"]:
            self.setUp()
            self.stale(can=why != "invalid")
            if why == "operator":
                self.c.stop("OPERATOR")
            if why == "id":
                self.case.frame(world(), tid=2)
            if why == "target":
                self.stale("TARGET_LOST", False)
            if why == "feedback":
                self.case.now += 0.41
                self.c.tick()
            for i in range(7):
                self.case.frame(world())
            self.assertFalse(self.c.active or any(self.c.last), why)

    def test_obstacle_during_recovery(self):
        self.stale()
        for _ in range(5):
            self.case.frame(world((0.40, 0.0)))
        self.assertFalse(any(self.c.last))
        self.case.frame(world())
        self.case.frame(world())
        self.assertFalse(any(self.c.last))
