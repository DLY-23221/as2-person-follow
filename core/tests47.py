"""Synthetic and integration regressions, no network or robot."""

import io, json, tempfile, time, unittest, threading
from contextlib import redirect_stdout
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import cv2
import numpy as np
from tests17 import world, sample, make_row, Follow, settings, MID
from ground21 import GroundMemory
from place47 import Place, locate, transform, unpack, valid, merge
from workers47 import Background, Latest


def scan(m, n, x=0, speed=0, rear=True, obstacles=(), time_s=None):
    t = time_s if time_s is not None else n / 10
    g = world(*obstacles, twist=(speed, 0, 0))
    if not rear:
        g.floor[: MID + 3] = False
    g.diag.update(
        scan_ns=round(t * 1e9), imu_error=0.01, pose_model="ODOM_DELTA_ASSUMED", odom30=[x, 0, 0]
    )
    f = sample(t, speed)
    f["position"] = [x, 0, 0]
    g.supported = m.sample(g, f, t, n)
    return g


class Online(unittest.TestCase):
    def setUp(self):
        self.mem = GroundMemory(online=True)
        self.assertEqual(scan(self.mem, 1).diag["map47"]["rear_cells"], 0)
        self.assertGreater(scan(self.mem, 2).diag["map47"]["rear_cells"], 0)
        self.mem.interrupt()

    def test_pivot_uses_observed_floor_only(self):
        g = scan(self.mem, 4, rear=False)
        self.assertFalse(g.floor[:MID].any())
        self.assertTrue(g.diag["map47"]["bridge"])
        self.assertFalse(g.rear37[0].dist.flags.writeable)
        r = make_row(4, d=3, px=500)
        p = Follow(settings(), 0.86).step(r, g)
        self.assertEqual(p["why"], "ALIGN_ONLY")
        self.assertEqual(p["cmd"][:2], [0, 0])
        self.assertIn("command", r["sweep17"]["supported47"])

    def test_current_obstacle_wins(self):
        g = scan(self.mem, 4, rear=False, obstacles=((0.4, 0), (-0.2, 0.1)))
        self.assertNotIn([-4, 2], g.diag["map47"]["rear"])
        p = Follow(settings(), 0.86).step(make_row(4, d=3, px=0), g)
        self.assertEqual(p["why"], "TRAJECTORY_BLOCKED")
        self.assertFalse(any(p["cmd"]))

    def test_late_data(self):
        g = scan(self.mem, 7, rear=False)
        self.assertEqual(g.diag["map47"]["reset"], "TIME_GAP")
        self.assertEqual(g.diag["map47"]["rear_cells"], 0)

    def test_duplicate(self):
        self.assertIsNone(scan(self.mem, 2).rear37)
        self.assertEqual(scan(self.mem, 3).diag["map47"]["rear_cells"], 0)

    def test_teleport(self):
        self.assertEqual(scan(self.mem, 3, x=0.08).diag["map47"]["reset"], "POSE_JUMP")

    def test_speed_and_rolling_grid(self):
        m = GroundMemory(online=True)
        for n in range(1, 45):
            g = scan(m, n, x=n * 0.06, speed=0.6)
            self.assertEqual(g.diag["map47"]["epoch"], 1)
        self.assertGreater(m.online.origin[0], 32)
        self.assertGreater(g.diag["map47"]["rear_cells"], 0)

    def test_expire_by_travel(self):
        for i in range(3, 37):
            g = scan(self.mem, i, x=0.04 * (i - 2), speed=0.4, rear=False)
        # Only recent, directly seen front cells can remain. A distant initial
        # observation cannot authorize arbitrary unseen lateral ground.
        self.assertEqual(g.diag["map47"]["epoch"], 1)
        self.assertGreater(g.diag["map47"]["distance_m"], 1.2)
        self.assertGreater(g.diag["map47"]["rear_cells"], 0)
        for i in range(37, 69):
            g = world(twist=(0.4, 0, 0))
            g.floor[:] = False
            g.floor[MID + 30, MID] = True
            g.diag.update(scan_ns=i * 10**8, imu_error=0.01)
            f = sample(i * 0.1, 0.4)
            f["position"] = [0.04 * (i - 2), 0, 0]
            self.mem.sample(g, f, i * 0.1, i)
        self.assertEqual(g.diag["map47"]["rear_cells"], 0)


def scene():
    return np.array(
        [(20, i) for i in range(-35, 31)]
        + [(i, 30) for i in range(-29, 20)]
        + [(5, i) for i in range(-19, 5)]
        + [(i, -13) for i in range(-27, -16)]
    )


def observation():
    g = world()
    g.floor[:] = False
    g.floor[MID, MID] = True
    g.place_features = scene()
    g.diag.update(map47={"epoch": 1}, odom30=[0, 0, 0])
    return g


class Archive(unittest.TestCase):
    def test_names(self):
        self.assertTrue(valid("实验室_3-A"))
        for x in ["..", "/a", "地图/a", "", None]:
            self.assertFalse(valid(x))

    def test_registration(self):
        x = scene()
        y = np.rint(transform(x, [18, -14, 1.572])).astype(int)
        tf = locate(y, x)
        self.assertLess(np.linalg.norm(transform(x, tf) - y, axis=1).mean(), 1)
        self.assertIsNone(locate(np.vstack([x, x + [180, 2]]), x))
        self.assertIsNone(locate(x, x[:40]))

    def test_create_load_relocalize_and_separate(self):
        with tempfile.TemporaryDirectory() as root:
            a = Place(root, "实验室", "a")
            g = observation()
            for _ in range(6):
                a.add(g)
            a.finish()
            self.assertEqual(a.status, "CREATED")
            self.assertTrue(a.base.with_suffix(".png").exists())
            b = Place(root, "实验室", "b")
            for _ in range(15):
                b.add(g)
            self.assertEqual(b.overlay(g), [])
            for _ in range(15):
                b.add(g)
            self.assertEqual(b.status, "ALIGNED")
            self.assertTrue(b.overlay(g))
            self.assertFalse(g.occupied.any())
            self.assertEqual(g.floor.sum(), 1)
            b.finish()
            self.assertEqual(b.status, "UPDATED")
            self.assertGreater(unpack(b.base)[:, 3].max(), 6)
            original = b.base.read_bytes()
            c = Place(root, "实验室", "c")
            g.place_features = np.empty((0, 2))
            for _ in range(32):
                c.add(g)
            c.finish()
            self.assertEqual(c.status, "SEPARATE")
            self.assertEqual(c.base.read_bytes(), original)
            self.assertEqual(Place(root, "走廊", "d").status, "NEW")

    def test_damaged_prior(self):
        with tempfile.TemporaryDirectory() as root:
            a = Place(root, "场地", "a")
            a.base.write_bytes(b"damaged")
            b = Place(root, "场地", "b")
            self.assertEqual(b.status, "PRIOR_INVALID")
            b.add(observation())
            b.finish()
            self.assertEqual(b.base.read_bytes(), b"damaged")

    def test_update_changed_cell(self):
        a = np.array([[4, 3, 0, 4, 5], [6, 7, 0, 3, 4]], np.int32)
        b = np.array([[4, 3, 3, 0, 0]], np.int32)
        c = merge(a, b, [0, 0, 0])
        self.assertEqual(sorted(c.tolist()), [[4, 3, 3, 0, 0], [6, 7, 0, 3, 4]])


class Pipeline(unittest.TestCase):
    def test_latest_only(self):
        event = threading.Event()

        def get(fds, n):
            if n >= 3:
                event.set()
                return None
            k = n + 1
            jpg = cv2.imencode(".jpg", np.full((10, 10, 3), k, np.uint8))[1].tobytes()
            return (k, k + 0.02, k, k * 10000, jpg, k)

        stream = Latest(None, lambda raw, stamp, n, tc: (raw, stamp, n, tc), get)
        try:
            self.assertTrue(event.wait(2))
            pair, img, ready, _, _ = stream.take()
            self.assertEqual(ready.result(timeout=1), (3, 30000, 3, 3))
            self.assertEqual(img[0, 0, 0], 3)
            self.assertEqual(stream.overwritten, 2)
            self.assertIsNone(stream.take())
        finally:
            stream.close()

    def test_end_to_end(self):
        import run

        class Detector(run.Vision45):
            def __init__(self):
                pass

            def __call__(self, im, on_segments=None):
                self.segments = [int(im[0, 0, 0])]
                on_segments(self.segments)
                return []

        def update(row, *args):
            n = row["seq"]
            row.update(make_row(n, d=3, px=0), target_id=1)
            return n

        def geometry(raw, stamp, tc, segments, *, seq, ready, identity34):
            row, target = identity34.result(timeout=2)
            self.assertEqual([raw, row["seq"], target, segments[0], ready], [seq] * 5)
            return observation()

        panel = Mock()
        panel.push.return_value = {"why": "PREVIEW_ONLY", "active": False}
        trace = io.StringIO()
        a = SimpleNamespace(live=False, mode="observe", distance=1.8, show=False, command="test")
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            ThreadPoolExecutor(1) as pool,
            patch.object(run, "xyz", return_value=[]),
        ):
            tap = run.Tap(
                a, settings(), Detector(), SimpleNamespace(update=update), panel, trace, Path(tmp)
            )
            tap.pool = pool
            tap.bg = Background(Place(tmp, "室内", "test"))
            tap.reader = Mock(overwritten=0)
            tap.input = Mock()
            tap.perception.frame = geometry
            try:
                for n in (1, 2, 4):
                    t = 10 + n / 10
                    ready = Future()
                    ready.set_result(n)
                    tap.reader.take.return_value = (
                        (n, t + 0.02, t, n * 10**8, b"", n),
                        np.full((1080, 1920, 3), n, np.uint8),
                        ready,
                        t + 0.023,
                        t + 0.025,
                    )
                    with patch("time.monotonic", return_value=t + 0.05):
                        tap.poll(None, 10, 12)
            finally:
                tap.close47()
            rows = list(map(json.loads, trace.getvalue().splitlines()))
            self.assertEqual([r["seq"] for r in rows], [1, 2, 4])
            self.assertEqual(panel.push.call_count, 3)
            self.assertTrue(tap.bg.place.base.exists())
            self.assertTrue(all("old_landmarks47" not in r for r in rows))
