"""Synthetic scans + real controller and guard, mock SDK. No network."""

from pathlib import Path
import sys, copy, unittest

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base.parent / "core"), str(base.parent)]
import numpy as np
from tests57 import scanframe
import tests50
from tests17 import make_row, sample
from path6 import MID
from recovery57 import observe
from drive56 import verified
from sim50 import grid, SCENES
from grid50 import M


def row(k, x=0.0, blocked=True, yaw=0.0, weak=False, obs=False, epoch=1):
    r, g = scanframe(k)
    r.update(make_row(k, d=2.55 - x))
    g.diag.update(
        odom30=[x, 0.0, yaw], plane=[0.0, 0.0, -0.4], pose_model="ODOM_DELTA_ASSUMED"
    )
    g.floor[: MID + 4, :] = False
    cells = []
    if blocked:
        cells = (
            np.argwhere(grid(SCENES["back"][0], np.array([x, 0.0, 0.0]))) - M
        ).tolist()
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
    rear = [[a, b] for a in range(-13, 1) for b in range(-9, 10)]
    g.diag["map47"] = dict(rear=rear, epoch=epoch)
    if weak:
        g.weak[MID - 10, MID] = True
    scans = np.array(
        [[1.0, 0.0, -0.40], [-0.52, 0.0, -0.15]] if obs else [[1.0, 0.0, -0.40]]
    )
    r.update(
        path=dict(g.diag, twist=g.twist),
        strips57=observe(g, scans),
        back57=True,
        trail58=True,
        map17=dict(
            floor=(np.argwhere(g.floor) - MID).tolist(),
            weak=[[-10, 0]] if weak else [],
            occ=cells,
            drops=[],
        ),
    )
    return r, g


class Checks58(unittest.TestCase):
    def setUp(self):
        self.h = tests50.Integration56()
        self.h.setUp()
        self.guard = self.h.guard
        self.guard.reverse57 = self.guard.retrace58 = True
        self.k = 0

    def feed(self, x=0.0, run=False, mut=None, **kw):
        self.k += 1
        self.h.t += 0.1
        r, g = row(self.k, x, **kw)
        if mut:
            mut(r, g)
        p = self.h.controller.step(r, g)
        p["t"] = self.h.t - 0.04
        self.r = r
        guard = self.guard
        f = sample(self.h.t)
        f["position"] = [x, 0.0, 0.0]
        guard.state(f)
        if run:
            if self.h.t - guard.service.checked > 0.7:
                guard.service.refresh("follow")
            guard.view(p)
            guard.auto_start(lambda: None, lambda: False)
            guard.tick()
        return p

    def warm(self):
        for x in np.linspace(-0.36, 0, 16):
            self.feed(float(x), blocked=False)

    def test_blind_retreat(self):
        self.warm()
        log = []
        x = 0.0
        for i in range(58):
            p = self.feed(x, run=True)
            log.append((self.r["nav50"]["mode"], p["why"], self.guard.reason()))
            x += 0.1 * min(0, self.guard.last[0])
            if self.r["nav50"]["mode"] == "REPLAN_AFTER_BACKUP":
                break
            if (
                self.r["nav50"]["mode"] == "PIVOT"
                and p["why"] == "NAV_PIVOT"
                and self.guard.need_stop
                and any(m == "BACKUP" for m, _, _ in log)
            ):
                break
        self.assertTrue(any(c[0] < 0 for c in self.h.client.commands), log)
        self.assertGreaterEqual(x, -0.201)
        self.assertLess(x, -0.04)
        self.assertTrue(any(m == "BACKUP" for m, _, _ in log), log)
        self.assertNotEqual(log[-1][0], "BACKUP", log)
        # Pivot is a forward/in-place command, so it no longer demands rear
        # ground. The mock never reports a heading change, so the guard keeps
        # issuing pivot motion; the retreat must not end parked in a hard stop.
        self.assertTrue(any(c[2] != 0 for c in self.h.client.commands), log)
        self.assertTrue(self.guard.need_stop)
        self.assertIsNone(self.guard.fault)
        print("closed_loop58", round(x, 4), len(self.h.client.commands), log[-1])

    def test_full_map_without_walk_history(self):
        for _ in range(8):
            packet = self.feed(run=True)
        self.assertEqual(packet["why"], "BACKUP57", self.r.get("rear58"))
        self.assertEqual(packet["proof57"]["remaining"], 0.20)
        self.assertEqual(self.r["rear58"]["source"], "ONLINE_MAP")
        self.assertLess(self.guard.last[0], 0)

    def test_contract(self):
        self.warm()
        self.feed()
        p = self.feed()
        self.assertEqual(p["why"], "BACKUP57", self.r["nav50"]["mode"])
        self.assertEqual(p["proof57"]["strip"]["points"], 0)
        self.assertTrue(verified(p))
        self.assertTrue(self.guard.accepts(p))
        for key, bad in (
            ("seq", -1),
            ("task", 2),
            ("required_m", 0.17),
            ("covered", 76),
            ("gap_m", 0.10),
            ("raw_ok", False),
            ("epoch", 0),
            ("stamp", 0),
        ):
            q = copy.deepcopy(p)
            q["proof57"]["trail58"][key] = bad
            self.assertFalse(verified(q))
        self.guard.retrace58 = False
        self.assertFalse(self.guard.accepts(p))
        self.guard.retrace58 = True
        self.assertTrue(self.guard.accepts(p))

    def test_alert(self):
        self.warm()
        self.feed()
        self.assertFalse(self.feed(obs=True)["valid"])
        self.assertEqual(self.r["rear58"]["reason"], "REAR_RETURN")
        self.assertFalse(self.feed(weak=True)["valid"])
        self.assertEqual(self.r["rear58"]["reason"], "REAR_WEAK")

    def test_missing_coverage_prevents_start(self):
        self.warm()

        def alter(r, g):
            r["path"]["map47"]["rear"] = [[0, 0]]

        self.assertFalse(self.feed(mut=alter)["valid"])
        self.assertEqual(self.r["rear58"]["reason"], "MAP_GAP")

    def test_map_reset_invalidates_reverse(self):
        self.warm()
        self.feed()
        def reset(row, world):
            row["path"]["map47"]["reset"] = "POSE_JUMP"
        self.assertFalse(self.feed(epoch=2, mut=reset)["valid"])
        self.assertEqual(self.r["rear58"]["reason"], "POSE_RESET")

    def test_rear_outer_corner_not_required(self):
        self.warm()

        def holes(r, g):
            rear = [
                c
                for c in g.diag["map47"]["rear"]
                if not (c[0] == -13 and -8 <= c[1] <= -1)
            ]
            g.diag["map47"]["rear"] = rear

        p = self.feed(run=True, blocked=False, mut=holes)
        s = self.h.controller.nav.scene56
        self.assertTrue(self.h.controller.nav.trail58.check(self.r, s, None))
        self.assertEqual(self.r["rear58"]["reason"], "SUPPORTED")
        self.assertEqual(self.r["rear58"]["covered"], 66)
        self.assertTrue(p["valid"])

    def test_shorter_legs_depend_only_on_mapped_extent(self):
        for limit, expected in ((-12, .20), (-11, .15), (-10, .10), (-9, .05), (-8, None)):
            with self.subTest(limit=limit):
                self.setUp()
                self.warm()
                def trim(row, world):
                    rear = row["path"]["map47"]["rear"]
                    rear[:] = [cell for cell in rear if cell[0] >= limit]
                for _ in range(7):
                    packet = self.feed(run=True, mut=trim)
                if expected is None:
                    self.assertFalse(packet["valid"])
                    self.assertEqual(self.r["rear58"]["reason"], "MAP_GAP")
                else:
                    self.assertTrue(verified(packet), self.r["rear58"])
                    self.assertEqual(packet["proof57"]["remaining"], expected)
                    self.assertLess(self.guard.last[0], 0)
                    position = 0.0
                    for _ in range(50):
                        position += self.guard.last[0] * 0.1
                        self.feed(position, run=True, mut=trim)
                        if self.r["nav50"].get("leg62"):
                            break
                    measured_mm = round(1000 * self.r["nav50"]["backed_m"])
                    self.assertAlmostEqual(measured_mm, round(1000 * expected), delta=5)
                    self.assertGreaterEqual(position, -expected)

    def test_live_veto(self):
        self.warm()
        for i in range(12):
            self.feed(run=True)
        self.assertTrue(self.guard.need_stop)
        self.feed(run=True, obs=True)
        self.assertFalse(self.guard.need_stop)
        self.assertGreater(self.h.client.stops, 0)

    def test_short_straight_segment(self):
        for x in np.linspace(-0.127, 0, 10):
            self.feed(float(x), blocked=False)
        self.feed()
        self.assertEqual(self.r["rear58"]["limit_m"], 0.2)
        self.assertEqual(self.r["nav50"]["mode"], "PREPARE_BACKUP")
        packet = self.feed()
        self.assertTrue(self.guard.accepts(packet))
        self.assertEqual(packet["proof57"]["remaining"], 0.2)

    def test_guard_rechecks_current_pose(self):
        self.warm()
        for _ in range(7):
            self.feed(run=True)
        self.assertLess(self.guard.last[0], 0)
        self.guard.feedback["position"][0] += 0.12
        self.guard.tick()
        self.assertFalse(self.guard.need_stop)
        self.assertEqual(self.guard.wait_reason45, "POSE_DISAGREEMENT")

    def test_current_stamp(self):
        self.warm()
        self.feed()
        self.assertFalse(
            self.feed(mut=lambda r, g: r["strips57"]["rear"].update(stamp58=7))["valid"]
        )
        self.assertEqual(self.r["rear58"]["reason"], "REAR_RETURN")

    def test_live_switches(self):
        import os, panel56, preview50
        from unittest.mock import patch

        opts = "--live --auto-follow --auto-search --allow-reverse --rear-trail --allow-sidestep --search-step --front-gap 0.50 --width 720 --max-forward 0.90".split()
        with (
            patch.object(sys, "argv", ["preview50.py", *opts, "跟随穿红色外套的人"]),
            patch("sys.stdin.isatty", return_value=True),
            patch.dict(os.environ, DISPLAY="mock", DASHSCOPE_API_KEY="offline"),
            patch("subprocess.Popen") as proc,
        ):
            args = preview50.parse()
            panel56.start(args, base, "follow")
            cmd = proc.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--max-forward") + 1], "0.9")
            for mode in [
                "--auto-follow",
                "--auto-search",
                "--auto-low",
                "--allow-reverse",
                "--rear-trail",
                "--allow-sidestep",
                "--search-step",
            ]:
                self.assertIn(mode, cmd)
            self.assertNotIn("DASHSCOPE_API_KEY", proc.call_args.kwargs["env"])
            self.assertEqual(args.distance, 0.86)

    def test_opt_in(self):
        self.warm()
        for i in range(3):
            p = self.feed(mut=lambda r, g: r.update(trail58=False))
        self.assertFalse(p["valid"])
        self.assertEqual(self.r["rear58"]["reason"], "NO_DIRECT_REAR")


if __name__ == "__main__":
    unittest.main(verbosity=2)
