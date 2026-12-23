"""Camera and page export tests using synthetic images only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os
import shutil
import sys
import unittest

import cv2
import numpy as np

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / "app"), str(base / "core"), str(base)]
from media66 import Recorder, timed_jpegs, export
from webshots import selected


class MediaTests(unittest.TestCase):
    def test_cli_opt_in(self):
        import preview50
        args = ["preview50.py", "--live", "--auto-follow", "--auto-low",
                "--auto-search", "--search-step", "--allow-reverse", "--rear-trail",
                "--leg-filter", "--corner-review", "--front-gap", "0.50",
                "--width", "720", "--imgsz", "640", "--max-forward", "0.90", "测试"]
        with patch.object(sys.stdin, "isatty", return_value=True), \
             patch.dict(os.environ, DISPLAY=":0", DASHSCOPE_API_KEY="offline"):
            with patch.object(sys, "argv", args):
                original = preview50.parse()
            with patch.object(sys, "argv", args+["--record-media","--shot-every","2.5"]):
                new = preview50.parse()
        self.assertFalse(original.record_media)
        self.assertEqual(vars(new),dict(vars(original),record_media=True,shot_every=2.5))

    def test_page_uses_timestamps_without_extra_shots_after_gap(self):
        frames = [[i,i+1,t] for i,t in enumerate((.08,.14,3.081,10.1,10.2,12.082))]
        self.assertEqual([x[1] for x in selected(frames,3.)],[1,3,4,6])

    def test_private_files_and_missing_frames(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            recorder = Recorder(root, 3.)
            hud = np.zeros((90,160,3),np.uint8)
            for k in (0,1,3,29,30,31,62):
                recorder.camera(k,100+k*.1,bytes([k]))
                recorder.hud(dict(t=100+k*.1,seq=k),hud)
            counts = recorder.close()
            self.assertEqual(counts["camera"],7)
            self.assertEqual(counts["hud"],3)
            self.assertEqual(counts["dropped"],0)
            self.assertFalse((root/"report").exists())
            jpegs = list(timed_jpegs(root/"media"))
            self.assertEqual(len(jpegs),63)
            self.assertEqual(jpegs[1],jpegs[2])
            self.assertEqual(jpegs[-1],bytes([62]))

    def test_low_disk_only_stops_recorder(self):
        with TemporaryDirectory() as tmp, patch("media66.shutil.disk_usage",return_value=SimpleNamespace(free=1)):
            recorder = Recorder(Path(tmp),3.)
            recorder.camera(1,0.,b"test")
            self.assertTrue(recorder.close()["error"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg not installed")
    def test_mp4_and_gif(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            recorder = Recorder(root,.3)
            for i in range(7):
                img = np.full((90,160,3),i*30,np.uint8)
                recorder.camera(i,i/10,cv2.imencode(".jpg",img)[1].tobytes())
                recorder.hud(dict(t=i/10,seq=i),img)
            self.assertEqual(recorder.close()["hud"],3)
            self.assertTrue(export(root,recorded=True))
            self.assertFalse((root/"media/camera.mjpg").exists())
            for name,n in (("first_person.mp4",7),("hud.gif",3)):
                cap = cv2.VideoCapture(str(root/"media"/name))
                count = 0
                while cap.read()[0]:
                    count += 1
                cap.release()
                self.assertEqual(count,n)


if __name__ == "__main__":
    unittest.main()
