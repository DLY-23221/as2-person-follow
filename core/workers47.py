"""Bounded work slots. No worker imports the SDK, sends commands or touches HighGUI."""

from concurrent.futures import Future, ThreadPoolExecutor
import threading, time
import cv2
import numpy as np
from link43 import latest
from wire43 import emit


class Latest:
    def __init__(self, fds, prepare, reader=latest):
        self.reader = reader
        self.fds = fds
        self.prepare = prepare
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.slot = None
        self.fault = None
        self.overwritten = 0
        self.thread = threading.Thread(target=self.run, name="pair47", daemon=True)
        self.thread.start()

    def run(self):
        seq = 0
        try:
            while not self.stopped.is_set():
                pair = self.reader(self.fds, seq)
                if not pair:
                    self.stopped.wait(0.002)
                    continue
                picked = time.monotonic()
                seq, rx, tc, stamp, jpg, raw = pair
                img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                ready = Future()
                with self.lock:
                    if self.slot is not None:
                        self.overwritten += 1
                    self.slot = (pair, img, ready, picked, time.monotonic())
                try:
                    ready.set_result(self.prepare(raw, stamp, seq, tc))
                except ValueError as e:
                    ready.set_exception(e)
                except BaseException as e:
                    ready.set_exception(e)
                    raise
        except BaseException as exc:
            with self.lock:
                self.fault = exc

    def take(self):
        with self.lock:
            if self.fault:
                raise self.fault
            item, self.slot = self.slot, None
            return item

    def close(self):
        self.stopped.set()
        self.thread.join()


class Background:
    def __init__(self, place):
        self.place = place
        self.renderer = ThreadPoolExecutor(1, thread_name_prefix="hud47")
        self.disk = ThreadPoolExecutor(1, thread_name_prefix="log47")
        self.archive = ThreadPoolExecutor(1, thread_name_prefix="site47")
        self.draw = self.write = self.job = None
        self.skipped = 0
        self.error = None

    def log(self, handle, r):
        if self.write is not None:
            self.write.result()
        self.write = self.disk.submit(emit, handle, **r)

    def record(self, g):
        if not g or not g.diag.get("map47") or self.error:
            return
        if self.job and not self.job.done():
            self.skipped += 1
            return
        if self.job:
            try:
                self.job.result()
            except Exception as exc:
                self.error = type(exc).__name__
                return
        self.job = self.archive.submit(self.place.add, g)

    def close(self):
        for ex in (self.renderer, self.disk, self.archive):
            ex.shutdown(wait=True)
        if self.write:
            self.write.result()
        if self.draw:
            self.draw.result()
        try:
            if self.job:
                self.job.result()
            if not self.error:
                self.place.finish()
        except Exception as exc:
            self.error = type(exc).__name__
        if self.error:
            print("场地地图未合并，后台保存异常", self.error, flush=True)
