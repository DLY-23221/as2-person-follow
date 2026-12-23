"""Offline regression tests for interrupted streams, numerical faults and latency."""
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import os

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "app"), str(root / "core"), str(root)]
from fast59 import Latency
from vision45 import Vision45
from host43 import exception_site
from pipeline62 import FrameFlow


class StreamTests(unittest.TestCase):
    def test_capture_exception_stops_and_preserves_diagnostics(self):
        from tempfile import TemporaryDirectory
        import host43
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            args = SimpleNamespace(seconds=0.,interface="test",mode="observe")
            tap = SimpleNamespace(last=1998,panel=Mock(),poll=Mock(
                side_effect=np.linalg.LinAlgError("invalid covariance")))
            def worker(args,role,out,*a):
                (out/(role+".ready")).touch()
                return Mock(poll=Mock(return_value=None),returncode=-15)
            with patch.object(host43,"start_worker",worker), \
                 patch.object(host43,"counters",side_effect=[dict(rx_errors=2),dict(rx_errors=3)]):
                capture=host43.record(args,dest,tap)
            tap.panel.capture_error.assert_called_once()
            tap.panel.cancel.assert_not_called()
            self.assertEqual(capture["fault66"]["seq"],1998)
            self.assertEqual(capture["problem"],"LinAlgError")
            self.assertEqual(capture["counters_delta"]["rx_errors"],1)
            self.assertFalse(capture["finished"])

    def test_forward_profile_and_explicit_override(self):
        import preview50
        for args, cap in [("--live --auto-follow",.9),
                          ("--live --auto-follow --max-forward 0.60",.6),
                          ("--live",.3),("--preview",.3)]:
            with patch.object(sys,"argv",["preview50.py",*args.split(),"测试"]), \
                 patch.object(sys.stdin,"isatty",return_value=True), \
                 patch.dict(os.environ, DISPLAY=":0", DASHSCOPE_API_KEY="offline"):
                self.assertEqual(preview50.parse().max_forward,cap)

    def test_numeric_fault_cannot_trigger_search_or_reverse(self):
        from follow56 import Follow
        f = Mock()
        f.pid.step.return_value = dict(valid=True,cmd=[-.45,0.,0.])
        r = dict(seq=1998,task=1,t_s=202.6,tracking_error66={"type":"LinAlgError"})
        search = Mock()
        out = Follow.step(f,r,Mock(),search=search)
        self.assertEqual(out["cmd"],[0.,0.,0.])
        self.assertFalse(out["valid"])
        search.inspect57.assert_not_called()
        f.reset.assert_called_once()

    def test_timestamp_gaps_and_slow_computation_are_distinct(self):
        costs = Latency()
        for seq, t, ns, cost in [(1150, 1., 100, 83.), (1151, 1.298, 400, 74.),
                                 (1152, 1.403, 500, 140.46), (1154,1.603,700,77.)]:
            row = dict(seq=seq,stamp_ns=ns*10**6,timing21=dict(to_send_ms59=cost))
            costs.add(row,t)
        report = costs.report()
        self.assertEqual(report["over_budget"],3)
        self.assertEqual(report["over_by_source66"],
                         dict(CLOUD_GAP=1, PROCESSING=1, SKIPPED_PAIR=1))

    def test_tracker_failure_drops_tracks_without_recycling_ids(self):
        v = Vision45.__new__(Vision45)
        v.mot = SimpleNamespace(tracked_stracks=[1], lost_stracks=[2],
                                frame_id=1998,gmc=Mock(),update=Mock(
                                side_effect=[np.linalg.LinAlgError("singular"), [[7]]]))
        v._prev_boxes, v._prev_feat = [0], [1]
        v.single_raw64 = dict(box=[1,2,3,4])
        self.assertEqual(v.tracks66(None,None,None), [])
        self.assertEqual(v.mot.frame_id,1998)
        self.assertFalse(v.mot.tracked_stracks or v.mot.lost_stracks)
        self.assertIsNone(v._prev_feat)
        self.assertIsNone(v.single_raw64)
        self.assertEqual(v.tracking_error66["type"], "LinAlgError")
        self.assertEqual(v.tracks66(None,None,None), [[7]])
        self.assertIsNone(v.tracking_error66)
        v.mot.update = Mock(side_effect=RuntimeError("bad data"))
        with self.assertRaises(RuntimeError):
            v.tracks66(None,None,None)

    def test_error_location_does_not_save_input_or_locals(self):
        try:
            raise np.linalg.LinAlgError("private contents")
        except np.linalg.LinAlgError as exc:
            info = exception_site(exc,1998)
        self.assertEqual(info["seq"],1998)
        self.assertEqual(info["stack"][-1]["file"],"tests66.py")
        self.assertNotIn("private", str(info))

    def test_same_frame_flow_and_degenerate_transform(self):
        first,second = object(),object()
        base = Mock(method="sparseOptFlow")
        base.apply.side_effect = [np.eye(2,3), np.zeros((2,3))]
        with ThreadPoolExecutor(1) as pool:
            flow = FrameFlow(base,pool)
            flow.start(first)
            np.testing.assert_array_equal(flow.apply(first,[]),np.eye(2,3))
            flow.start(second)
            np.testing.assert_array_equal(flow.apply(second,[]),np.eye(2,3))
            self.assertEqual(base.apply.call_count,2)
            self.assertEqual(flow.invalid,1)


if __name__=="__main__":
    unittest.main()
