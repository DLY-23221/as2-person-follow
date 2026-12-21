"""No DDS or robot. Use a deterministic clock and fake SportClient."""
import unittest
from reverse63 import trial, prepare, PROFILES, assessment, OBSERVATIONS, compare


class Fixture:
    def __init__(self, velocity=-.05):
        self.t = 0.
        self.velocity = velocity
        self.moves = []
        self.commands = []
        self.stops = 0
        self.code = 0
        self.silent = False
        self.level = 0
        self.cancel = float("inf")

    def read(self):
        if self.silent and self.moves:
            return None
        dt = self.t - self.moves[0] if self.moves else 0.
        runtime = self.end if self.stops else dt
        return dict(t=self.t, position=[0., runtime*self.velocity, 0.], heading=1.5707963267948966,
                    speed=abs(self.velocity) if self.moves and not self.stops else 0.,
                    vz=0., gyro=0., yaw=0., error=0, mode=3, pitch=0., roll=0., qnorm=1.)

    def GetState(self, out):
        out.update(process_state=0, fsm_id=3, fsm_name="NORMAL_WALK", speed_level=self.level)
        return 0

    def Move(self, x, y, w):
        assert -.6 <= x <= -.01 and y == w == 0
        self.commands.append(x)
        self.moves.append(self.t)
        return self.code

    def StopMove(self):
        self.stops += 1
        self.end = self.t - self.moves[0]
        return 0

    def sleep(self, dt):
        self.t += dt

    def run(self, profile=None, **params):
        report = {}
        trial(self, self, report, lambda: self.t >= self.cancel, lambda: self.t, self.sleep,
              profile=profile, **params)
        return report


class TestReverse(unittest.TestCase):
    def test_custom_cli_to_moves_and_summary(self):
        import io, json, tempfile
        from contextlib import redirect_stdout
        from pathlib import Path
        from reverse63 import parse_request
        self.assertIsNone(parse_request(["--summary"]))
        self.assertEqual(Fixture().run(**parse_request(["--live"]))["profile"], "B")
        self.assertEqual(Fixture().run(**parse_request(["--live", "--profile", "a"]))["profile"], "A")
        opts = parse_request("--live --speed -0.075 --duration 0.45".split())
        c = Fixture(-.075)
        r = c.run(**opts)
        self.assertEqual(set(c.commands), {-.075})
        self.assertEqual((r["reason"], c.stops), ("TIME_LIMIT", 1))
        self.assertAlmostEqual(c.end, .45, delta=.006)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "AS2_reverse_test_CUSTOM.json").write_text(json.dumps(r))
            with redirect_stdout(io.StringIO()) as log:
                compare(folder)
            self.assertRegex(log.getvalue(), r"CUSTOM\s+-0\.075\s+0\.45\s")

    def test_custom_cli_rejects_ambiguous_requests(self):
        import io
        from contextlib import redirect_stderr
        from reverse63 import parse_request
        pair = "--speed -0.075 --duration 0.45"
        for args in ("--summary "+pair, "--live --profile A "+pair, "--live --speed -0.05",
                     "--live --duration 0.2", "--live "+pair+" --duration 0.5",
                     "--live "+pair+" --speed -0.08", "--live --profile A --profile B",
                     "--live --speed nan --duration 0.4", "--live --speed -0.12 --duration 10.01"):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_request(args.split())

    def test_custom_api_bounds_before_motion(self):
        for vx, limit in ((0., .2), (.1, .2), (-.601, .1), (-.009, .601), (-.08, 10.01),
                          (-.05, .09), (-.05, float("inf")), (float("nan"), .3), (-.05, True)):
            c = Fixture()
            with self.subTest(vx=vx, limit=limit), self.assertRaises(ValueError):
                c.run(speed=vx, duration=limit)
            self.assertFalse(c.moves)

    def test_independent_speed_and_time_limits(self):
        from reverse63 import parse_request
        for vx in (-.6, -.12, -.01):
            for seconds in (.1, 1.5, 10.):
                with self.subTest(vx=vx, seconds=seconds):
                    opts = parse_request(["--live", "--speed", str(vx), "--duration", str(seconds)])
                    c = Fixture(0.)
                    r = c.run(**opts)
                    self.assertEqual(set(c.commands), {vx})
                    self.assertEqual((r["reason"], c.stops), ("TIME_LIMIT", 1))
                    self.assertAlmostEqual(c.end, seconds, delta=.006)

    def test_custom_still_stops_early(self):
        for motion, reason in ((.05, "WRONG_DIRECTION"), (-.08, "DISTANCE"), (.191, "DEVIATION")):
            c = Fixture(motion)
            r = c.run(speed=-.6, duration=10.)
            self.assertEqual((r["reason"], c.stops), (reason, 1))
            self.assertLess(c.end, 1.2)
            if reason == "DEVIATION":
                self.assertIn("0.191", r["stop_detail"])

    def test_command_speed_is_allowed_only_for_reverse_motion(self):
        for velocity, reason in ((-.2606, "DISTANCE"), (-.30, "DISTANCE"),
                                 (-.31, "DEVIATION"), (.2606, "DEVIATION")):
            with self.subTest(velocity=velocity):
                c = Fixture(velocity)
                r = c.run(speed=-.30, duration=5.)
                self.assertEqual(r["reason"], reason)
                self.assertEqual(c.stops, 1)
                if reason == "DISTANCE":
                    self.assertGreaterEqual(r["back_cm"], 5.)

    def test_sideways_speed_does_not_get_reverse_allowance(self):
        class Sliding(Fixture):
            def read(self):
                f = super().read()
                f["position"][0] = f["position"][1]
                f["position"][1] *= .1
                return f
        r = Sliding(-.2606).run(speed=-.3, duration=5.)
        self.assertEqual(r["reason"], "DEVIATION")
        self.assertLess(abs(r["side_cm"]), 3.)

    def test_repeated_control_ticks_preserve_last_reverse_sample(self):
        class SlowFeedback(Fixture):
            def read(self):
                if self.moves and not self.stops and self.t - self.previous_t < .045:
                    return None
                self.previous_t = self.t
                return super().read()
        r = SlowFeedback(-.2606).run(speed=-.3, duration=5.)
        self.assertEqual(r["reason"], "DISTANCE")

    def test_unclear_observation_is_not_evidence_of_direction(self):
        r = Fixture(-.05).run("A")
        r["observed"] = OBSERVATIONS[b"0"]
        self.assertEqual(assessment(r), "看不清，方向未确认")
        r["reason"] = "WRONG_DIRECTION"
        self.assertEqual(assessment(r), "异常，暂停试验")

    def test_review_only_removes_confirmation_and_preserves_source(self):
        import io, json, tempfile
        from contextlib import redirect_stdout
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "AS2_reverse_test_A.json"
            raw = json.dumps(dict(Fixture(-.05).run("A"), observed="BACK"))
            path.write_text(raw)
            (folder / "reverse_unclear.json").write_text(json.dumps([path.name]))
            with redirect_stdout(io.StringIO()) as log:
                compare(folder)
            self.assertIn("看不清，方向未确认", log.getvalue())
            self.assertEqual(path.read_text(), raw)
            path.write_text(json.dumps(dict(json.loads(raw), observed="FORWARD")))
            with redirect_stdout(io.StringIO()) as log:
                compare(folder)
            self.assertIn("异常，暂停试验", log.getvalue())

    def test_single_profile_is_bounded_and_stops_on_forward_motion(self):
        self.assertEqual(PROFILES, {"A": (-.05,.6), "B": (-.05,1.2),
                                    "C": (-.08,.6), "D": (-.08,1.2),
                                    "E": (-.10,.6), "F": (-.12,.6)})
        for name, (vx, limit) in PROFILES.items():
            for v in (vx, 0., .05):
                c = Fixture(v)
                r = c.run(name)
                self.assertEqual(set(c.commands), {vx})
                self.assertEqual(c.stops, 1)
                self.assertLessEqual(c.end, limit+.006)
                self.assertTrue(r["settling"])
                self.assertEqual(r["profile"], name)
                self.assertEqual(r["reason"], "WRONG_DIRECTION" if v>0 else
                                 "DISTANCE" if -v*limit >= .05 else "TIME_LIMIT")
                self.assertAlmostEqual(r["at_stop_cm"], -v*c.end*100, places=2)
                self.assertEqual(r["back_cm"],r["at_stop_cm"])
                self.assertNotEqual(assessment(r), "方向一致")
                r["observed"] = "BACK"
                self.assertEqual(assessment(r) == "方向一致", v<0)
                r["observed"] = "FORWARD"
                self.assertNotEqual(assessment(r), "方向一致")

    def test_unknown_profile_never_moves(self):
        c = Fixture()
        with self.assertRaises(ValueError):
            c.run("ALL")
        self.assertFalse(c.moves)

    def test_extended_profiles_keep_feedback_and_operator_stops(self):
        for profile in ("E", "F"):
            for key, value in (("silent", True), ("code", 3104), ("cancel", .25)):
                c = Fixture()
                setattr(c, key, value)
                with self.assertRaises(RuntimeError):
                    c.run(profile)
                self.assertEqual(c.stops, 1)
                self.assertLess(c.end, .2)
            self.assertEqual(Fixture(-.19).run(profile)["reason"], "DEVIATION")

    def test_first_cm_excludes_single_spike_and_settling(self):
        from reverse63 import sustained_cm
        for profile in ("A", "C", "E", "F"):
            vx, _ = PROFILES[profile]
            r = Fixture(vx).run(profile)
            self.assertAlmostEqual(sustained_cm(r), .01/abs(vx), delta=.006)
        r = Fixture(0.).run("E")
        r["samples"][10]["position"][1] = -.02
        r["settling"][-1]["position"][1] = -.04
        self.assertIsNone(sustained_cm(r))
        self.assertIsNone(sustained_cm(Fixture(.05).run("E")))

    def test_wrong_direction_during_settling_is_flagged(self):
        r = Fixture(-.08).run("C")
        r.update(observed="BACK", back_cm=-1.51)
        self.assertIn("暂停", assessment(r))

    def test_forward_during_settling_is_not_a_success(self):
        r = Fixture(-.05).run("C")
        r.update(observed="BACK", back_cm=-.4)
        self.assertNotEqual(assessment(r), "方向一致")

    def test_low_requires_separate_key_and_readback_before_start(self):
        for applied in (False, True):
            c = Fixture()
            c.level = 1
            keys = []
            def gear(level):
                self.assertEqual(keys, [b"l"])
                if applied:
                    c.level = level
                return 0
            c.SpeedLevel = gear
            def run():
                prepare(c, c, lambda: False, lambda k, msg: keys.append(k), lambda: c.t, c.sleep)
            if applied:
                run()
                self.assertEqual(keys, [b"l", b"b"])
            else:
                with self.assertRaisesRegex(RuntimeError, "NEED_LOW"):
                    run()
                self.assertEqual(keys, [b"l"])
            self.assertFalse(c.moves)

    def test_direction_and_cap(self):
        for v, reason in ((-.05, "DISTANCE"), (.05, "WRONG_DIRECTION"), (0., "TIME_LIMIT")):
            c = Fixture(v)
            r = c.run()
            self.assertEqual(r["reason"], reason)
            self.assertTrue(r["stopped"])
            self.assertEqual(c.stops, 1)
            self.assertLessEqual(c.end, 1.21)
            self.assertAlmostEqual(r["back_cm"], -100*c.end*v, places=2)

    def test_abort(self):
        for key, value in (("silent", True), ("code", 3104), ("cancel", .25)):
            c = Fixture()
            setattr(c, key, value)
            with self.assertRaises(RuntimeError):
                c.run()
            self.assertEqual(c.stops, 1)
            if key == "code":
                self.assertEqual(len(c.moves), 1)

    def test_no_motion_on_bad_preflight(self):
        for key, value in (("level", 1), ("cancel", 0.)):
            c = Fixture()
            setattr(c, key, value)
            with self.assertRaises(RuntimeError):
                c.run()
            self.assertFalse(c.moves)

    def test_stop_failure(self):
        c = Fixture()
        c.StopMove = lambda: 3104
        with self.assertRaisesRegex(RuntimeError, "STOP_UNCONFIRMED"):
            c.run()


if __name__ == "__main__":
    unittest.main()
