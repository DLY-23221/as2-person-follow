"""Overlapped preparation without speculative motion/identity or stale pairing."""

import time, os, multiprocessing, threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from collections import deque
from contextlib import contextmanager
import cv2
import numpy as np
import link43
import workers47
from fast59 import Background as Base, write_row


def warm():
    cv2.setNumThreads(1)
    os.environ.pop("DASHSCOPE_API_KEY", None)
    os.nice(8)
    return os.getpid()


def fit(landmarks, live):
    from maps57 import match60

    report = {}
    t = time.monotonic()
    result = match60(landmarks, live, report)
    report["elapsed_ms62"] = round((time.monotonic() - t) * 1000, 3)
    return result, report


@contextmanager
def isolated():
    # Geometry only. Never fork a CUDA or DDS context.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        pool.submit(warm).result(timeout=60)
        yield pool


class FrameFlow:
    """Run sparse optical flow on exactly the frame accepted by the consumer."""
    def __init__(self, base, pool):
        self.base = base
        self.pool = pool
        self.pending = None
        self.wait_ms = None
        self.invalid = 0

    def start(self, frame):
        # sparseOptFlow does not depend on YOLO boxes. Never advance on
        # speculative images in the replaceable reader slot.
        if self.pending is not None:
            self.reset_params()
        self.pending = (frame, self.pool.submit(self.base.apply, frame))

    def apply(self, frame, detections=None):
        item, self.pending = self.pending, None
        start = time.monotonic()
        try:
            if item is None:
                warp = self.base.apply(frame, detections)
            elif item[0] is frame:
                warp = item[1].result()
            else:
                item[1].result()
                warp = None
        except (cv2.error, np.linalg.LinAlgError):
            warp = None
        finally:
            self.wait_ms = round((time.monotonic()-start)*1000,3)
        # Do not collapse the track covariance with a singular affine map.
        if (warp is None or np.shape(warp) != (2,3) or not np.isfinite(warp).all()
                or abs(warp[0,0]*warp[1,1]-warp[0,1]*warp[1,0]) < 1e-6):
            self.invalid += 1
            self.base.reset_params()
            return np.eye(2,3)
        return warp

    def reset_params(self):
        if self.pending is not None:
            from concurrent.futures import wait
            wait([self.pending[1]])
            self.pending = None
        self.base.reset_params()


class Latest(workers47.Latest):
    def __init__(self, fds, prepare, reader=link43.latest, *, detect=None, size=None):
        self.detect = detect
        self.size = size
        self.available = threading.Event()
        # One owner for YOLO. No ReID, tracking, planner or drive state here.
        self.detector = ThreadPoolExecutor(1, thread_name_prefix="detect63") if detect else None
        super().__init__(fds, prepare, reader)

    def wait_ready(self, timeout):
        return self.available.wait(timeout)

    def take(self, timeout=0.):
        if timeout:
            self.available.wait(timeout)
        self.available.clear()
        return super().take()

    def close(self):
        super().close()
        if self.detector:
            self.detector.shutdown(cancel_futures=True)

    def prediction(self, ticket, image, size):
        guessed, future = ticket
        if guessed != size:
            # The previous frame changed tracking state after this image arrived.
            future.cancel()
            future = self.detector.submit(self.detect, image, size)
        return future.result()

    def run(self):
        seq = 0
        existing = 0
        early = {}
        self.launched = 0
        self.paired = 0
        try:
            with ThreadPoolExecutor(1, thread_name_prefix="cloud62") as pool:
                while not self.stopped.is_set():
                    # Read the committed cloud immediately; JPEG RPC runs in parallel.
                    i = link43.INDEX.unpack(
                        os.pread(self.fds["lidar"], link43.INDEX.size, 0)
                    )[0]
                    if i > existing:
                        b = link43.fetch(self.fds["lidar"], "lidar", i)
                        if b and b[0] == b[1] and b[2] > 0:
                            existing = i
                            for n in list(early):
                                if n < i - 1:
                                    early.pop(n)[3].cancel()
                            raw = b[3]
                            job = pool.submit(self.prepare, raw, b[2], i, b[0])
                            early[i] = (b[0], b[2], raw, job)
                            self.launched += 1
                    pair = self.reader(self.fds, seq)
                    if not pair:
                        self.stopped.wait(0.001)
                        continue
                    picked = time.monotonic()
                    seq, rx, tc, stamp, jpg, raw = pair
                    prior = early.pop(seq, None)
                    if prior is not None:
                        if prior[0] != tc or prior[1] != stamp or prior[2] != raw:
                            raise ValueError("MIXED_SCAN62")
                        job = prior[3]
                        self.paired += 1
                        del prior
                    else:
                        # A race at a ring write must not advance the joint stream out of order.
                        if seq < existing:
                            continue
                        existing = seq
                        job = pool.submit(self.prepare, raw, stamp, seq, tc)
                    image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError("BAD_JPEG62")
                    with self.lock:
                        if self.slot is not None:
                            self.overwritten += 1
                            self.slot[2].cancel()
                            if self.detector:
                                self.slot[5][1].cancel()
                        self.slot = pair, image, job, picked, time.monotonic()
                        if self.detector:
                            size = self.size()
                            self.slot += ((size, self.detector.submit(self.detect, image, size)),)
                        self.available.set()
        except BaseException as exc:
            with self.lock:
                self.fault = exc
                self.available.set()


class Background(Base):
    def __init__(self, site):
        super().__init__(site)
        self.writes = deque()
        self.peak = 0

    def log(self, handle, r):
        while self.writes and self.writes[0].done():
            self.writes.popleft().result()
        if len(self.writes) >= 24:
            # Bound memory without dropping trace rows. Independent guard remains active.
            self.writes.popleft().result()
        self.writes.append(self.disk.submit(write_row, handle, dict(r)))
        self.peak = max(self.peak, len(self.writes))

    def close(self):
        super().close()
        for job in self.writes:
            job.result()


class RecordedOnly:
    def scan(self, raw, dt, tc):
        return None, {"status": "LOG_ONLY", "matches": 0, "left_cell": 0}
