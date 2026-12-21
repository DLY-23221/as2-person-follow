"""No SDK calls. Recorded command pair, timings, fake camera and map."""

from pathlib import Path
import gc, io, json, sys, threading, time, unittest
from unittest.mock import patch

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base.parent / "core"), str(base.parent)]
import numpy as np
import tests50, tests58, fast59
from tests17 import sample
from follow17 import cells
from drive56 import FRAME_MAX


class Reference(unittest.TestCase):
    def setUp(self):
        self.a, self.b = json.loads((base / "case348.json").read_text())
        self.h = tests50.Integration56()
        self.h.setUp()
        g = self.g = self.h.guard
        g.scan_enabled = g.active = True
        g.auto_task = 1
        g.session = (1, 1)
        self.feed(self.a)
        self.assertEqual(g.yaw_ref44, ((1, 1), 347, 0.86, self.a["t"]))

    def feed(self, p, delay=0.11):
        self.h.t = p["t"] + delay
        self.g.state(sample(self.h.t))
        self.g.service.refresh("follow")
        self.g.view(p)

    def test_348(self):
        self.assertTrue(self.g.accepts(self.b))
        self.feed(self.b, 0.134)
        self.assertIsNone(self.g.fault)
        self.assertTrue(self.g.accepts(self.b))
        self.assertEqual(self.g.yaw_ref44[1], 347)
        self.assertEqual(self.g.auto_task, 1)

    def hold(self):
        self.assertIsNone(self.g.fault)
        self.assertFalse(self.g.frame["valid"])
        self.assertEqual(self.g.frame["cmd"], [0.0, 0.0, 0.0])
        self.assertEqual(self.g.auto_task, 1)
        self.assertFalse(self.h.client.commands)

    def test_return_to_nav(self):
        self.feed(self.b)
        self.assertEqual(self.g.hits, 2)
        import copy

        p = copy.deepcopy(self.a)
        p.update(t=self.b["t"] + 0.1, seq=349, stamp=self.b["stamp"] + 100000000)
        p["corridor38"].update(seq=349, stamp=p["stamp"])
        self.feed(p)
        self.assertEqual(self.g.hits, 3)
        self.assertEqual(self.g.yaw_ref44[1], 349)
        self.assertIsNone(self.g.fault)

    def test_still_stopping(self):
        self.g.verify = self.h.t
        self.feed(self.b)
        self.hold()

    def test_ref_mismatch(self):
        self.b["align57"]["ref"] -= 1
        self.feed(self.b)
        self.hold()

    def test_age(self):
        self.feed(self.b, 0.15)
        self.hold()

    def test_mixed(self):
        self.feed(dict(self.b, valid=False, cmd=[0.0, 0.0, 0.0], why="MIXED_DEPTH"))
        self.hold()

    def test_fault(self):
        self.feed(dict(self.b, seq=345))
        self.assertTrue(self.g.fault)

    def test_timeout(self):
        self.assertEqual(FRAME_MAX, 0.24)
        self.g.need_stop = True
        self.h.t = self.a["t"] + 0.246
        self.g.state(sample(self.h.t))
        self.g.tick()
        self.assertFalse(self.g.need_stop)
        self.assertEqual(self.g.auto_task, 1)
        self.assertTrue(
            any(
                x.get("why") == "FRAME_STALE" and x["age_ms59"] >= 240
                for x in self.h.events
                if x["event"] == "STOP"
            )
        )
        self.assertIsNone(self.g.fault)


class Pipeline(unittest.TestCase):
    def test_timeout_resume(self):
        h = tests50.Integration56()
        h.setUp()
        h.send(14)
        n = len(h.client.commands)
        self.assertGreater(n, 0)
        h.t += 0.21
        h.guard.state(sample(h.t))
        h.guard.tick()
        self.assertFalse(h.guard.need_stop)
        self.assertEqual(h.guard.auto_task, 1)
        h.send(22)
        self.assertGreater(len(h.client.commands), n)
        self.assertIsNone(h.guard.fault)

    def test_pair(self):
        barrier = threading.Barrier(2, timeout=3)

        def prepare(raw, stamp, seq, tc):
            barrier.wait()
            return (raw, stamp, seq, tc)

        def decode(*args):
            barrier.wait()
            return 12

        def reader(fds, seq):
            if seq < 2:
                return (seq + 1, 10.0, 9.99, 20 + seq, b"JPEG", bytes([seq]))

        with patch.object(fast59.cv2, "imdecode", decode):
            slot = fast59.Latest(None, prepare, reader)
            try:
                end = time.monotonic() + 4
                while (
                    not slot.overwritten and not slot.fault and time.monotonic() < end
                ):
                    time.sleep(0.001)
                pair, img, job, *_ = slot.take()
                self.assertEqual(slot.overwritten, 1)
                self.assertEqual((pair[0], img), (2, 12))
                self.assertEqual(job.result(), (bytes([1]), 21, 2, 9.99))
                self.assertIsNone(slot.take())
            finally:
                slot.close()

    def test_grid_and_log(self):
        r, g = tests58.row(35)
        grid = fast59.grid_record(g, cells)
        out = io.StringIO()
        bg = fast59.Background(None)
        bg.place = type("Place", (), {"finish": lambda self: None})()
        bg.log(out, dict(map17=grid, place57=dict(walls=np.array([[1, 2]]))))
        bg.close()
        row = json.loads(out.getvalue())
        self.assertEqual(row["map17"]["floor"], cells(g.floor))
        self.assertEqual(
            row["map17"]["floor50"],
            (np.argwhere(g.floor) - np.array(g.floor.shape) // 2).tolist(),
        )
        self.assertEqual(row["place57"]["walls"], [[1, 2]])
        self.assertIsInstance(grid["floor50"], np.ndarray)
        r["map17"] = grid
        h = tests50.Integration56()
        h.setUp()
        h.controller.step(r, g)
        self.assertIn("nav50", r)

    def test_timing(self):
        lat = fast59.Latency()
        for tc, ms in ((1.0, 103.0), (1.1, 145.0), (1.2, 130.0)):
            lat.add(dict(timing21=dict(to_send_ms59=ms)), tc)
        self.assertEqual(lat.report()["over_budget"], 1)
        self.assertEqual(lat.report()["intervals"], 2)
        self.assertEqual(lat.report()["to_send_ms59"][0], 130.0)

    def test_restore(self):
        before = gc.get_threshold()
        timer = fast59.Timing()
        with self.assertRaises(ValueError), timer.run():
            gc.collect()
            self.assertTrue(timer.full)
            self.assertGreater(timer.delta(), 0.0)
            raise ValueError()
        self.assertEqual(before, gc.get_threshold())
        self.assertNotIn(timer.sample, gc.callbacks)

    def test_reason(self):
        r = dict(back57=True, nav50=dict(mode="DRIVE"), rear58=dict(reason="SUPPORTED"))
        p = dict(why="NAV_DRIVE", valid=True, cmd=[0.1, 0, 0])
        self.assertEqual(fast59.reverse_reason(r, p), "FORWARD_ROUTE")
        self.assertEqual(
            fast59.reverse_reason(r, dict(p, why="PROCESS_STALE")), "STALE"
        )
        self.assertEqual(
            fast59.reverse_reason(r, dict(p, cmd=[-0.05, 0, 0])), "BACKUP_PLANNED"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
