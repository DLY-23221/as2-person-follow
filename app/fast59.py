"""Same-frame pipeline and bounded asynchronous trace. No motion API."""

import gc
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import workers47
from wire43 import emit


class Latest(workers47.Latest):
    def run(self):
        seq = 0
        try:
            # One scan in flight plus a replaceable completed-pair slot.
            with ThreadPoolExecutor(1, thread_name_prefix="raw59") as pool:
                while not self.stopped.is_set():
                    pair = self.reader(self.fds, seq)
                    if not pair:
                        self.stopped.wait(0.001)
                        continue
                    picked = time.monotonic()
                    seq, rx, tc, stamp, jpg, raw = pair
                    job = pool.submit(self.prepare, raw, stamp, seq, tc)
                    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    with self.lock:
                        if self.slot is not None:
                            self.overwritten += 1
                        self.slot = (pair, img, job, picked, time.monotonic())
                    try:
                        job.result()
                    except ValueError:
                        pass  # propagated to the exact consumer via the same Future
        except BaseException as exc:
            with self.lock:
                self.fault = exc


def grid_record(g, cells):
    coords = np.argwhere(g.floor) - np.array(g.floor.shape) // 2
    coords.setflags(write=False)
    hazard = np.argwhere(g.occupied | g.weak | g.down) - np.array(g.floor.shape) // 2
    return dict(
        floor=coords[(abs(coords) <= 24).all(axis=1)],
        floor50=coords,
        # Near-field diagnostics are cropped. Revoke floor votes in the
        # rest of the observation window too, including on offline replay.
        distant63=hazard[(abs(hazard) > 24).any(axis=1)],
        occ=cells(g.occupied),
        weak=cells(g.weak),
        drops=cells(g.down),
    )


def write_row(handle, row):
    for k in ("map17", "place57"):
        if k in row:
            row[k] = {
                name: v.tolist() if isinstance(v, np.ndarray) else v
                for name, v in row[k].items()
            }
    emit(handle, **row)


class Background(workers47.Background):
    def log(self, handle, r):
        if self.write is not None:
            self.write.result()
        self.write = self.disk.submit(write_row, handle, dict(r))


class Timing:
    def __init__(self):
        self.started = None
        self.ms = 0.0
        self.last = 0.0
        self.full = 0

    def sample(self, phase, info):
        if phase == "start":
            self.started = time.monotonic()
        elif self.started is not None:
            self.ms += 1000 * (time.monotonic() - self.started)
            self.full += int(info["generation"] == 2)
            self.started = None

    def delta(self):
        spent = self.ms - self.last
        self.last = self.ms
        return round(spent, 3)

    @contextmanager
    def run(self):
        # Only the standalone perception process. Keep cyclic GC enabled.
        # Move long-lived model objects out of recurring full-heap scans.
        old = gc.get_threshold()
        freeze = hasattr(gc, "freeze") and not gc.get_freeze_count()
        gc.collect()
        if freeze:
            gc.freeze()
        gc.set_threshold(max(old[0], 24000), old[1], old[2])
        gc.callbacks.append(self.sample)
        try:
            yield
        finally:
            gc.callbacks.remove(self.sample)
            gc.set_threshold(*old)
            if freeze:
                gc.unfreeze()


def reverse_reason(r, p):
    nav = r["nav50"]
    mode = nav.get("planner_mode56", nav.get("mode"))
    if p.get("why") == "PROCESS_STALE":
        return "STALE"
    if not r.get("back57"):
        return "DISABLED" if r.get("path", {}).get("status") == "OK" else "NO_SCAN"
    if p.get("valid") and p["cmd"][0] < 0:
        return "BACKUP_PLANNED"
    if p.get("action57") in ("SCAN", "VIEWPOINT", "ALIGN"):
        return p["action57"]
    if mode in ("DRIVE", "PIVOT"):
        return "FORWARD_ROUTE" if p.get("valid") else "HOLD_" + p["why"]
    if mode and mode.endswith("_NO_REAR"):
        return mode + "_" + (r.get("rear58") or {}).get("reason", "UNSUPPORTED")
    return mode or p["why"]


class Latency:
    """Bounded histogram samples. Deadline measured from previous scan, not previous send."""

    def __init__(self):
        from collections import deque

        self.prev = None
        self.previous_pair = None
        self.over_by_source = {}
        self.over_after = {}
        self.values = deque(maxlen=6000)
        self.over = 0
        self.count = 0

    def add(self, r, tc):
        t = r["timing21"]
        if self.prev is not None:
            from limits6 import FRAME_MAX

            span = round((tc - self.prev) * 1000 + t["to_send_ms59"], 3)
            t["since_prev_scan_ms59"] = span
            self.over += int(span > 1000 * FRAME_MAX)
            elapsed = (tc - self.prev) * 1000
            t["pair_interval_ms66"] = round(elapsed, 3)
            seq, stamp = self.previous_pair
            if stamp is not None and r.get("stamp_ns") is not None:
                t["cloud_interval_ms66"] = round((r["stamp_ns"]-stamp)*1e-6, 3)
            if span > 1000 * FRAME_MAX:
                if seq is not None and r.get("seq") is not None and r["seq"] != seq+1:
                    cause = "SKIPPED_PAIR"
                elif t.get("cloud_interval_ms66", 0) >= 150:
                    cause = "CLOUD_GAP"
                elif elapsed >= 150:
                    cause = "DELIVERY_GAP"
                else:
                    cause = "PROCESSING"
                t["over_source66"] = cause
                self.over_by_source[cause] = self.over_by_source.get(cause, 0) + 1
                if seq is not None:
                    self.over_after[seq] = cause
            self.count += 1
        self.prev = tc
        self.previous_pair = (r.get("seq"), r.get("stamp_ns"))
        self.values.append(t)

    def stale_events(self, path):
        """The guard logs the LAST installed frame, before a late replacement."""
        from collections import Counter
        import json
        reasons = {"STOP": Counter(), "DISARM": Counter()}
        if path.is_file():
            with path.open() as f:
                for line in f:
                    if '"FRAME_STALE"' not in line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    name = event.get("event")
                    if name in reasons and event.get("why") == "FRAME_STALE":
                        reasons[name][self.over_after.get(event.get("seq"),"UNRESOLVED")] += 1
        return {name: dict(values) for name,values in reasons.items()}

    def report(self):
        result = dict(
            over_budget=self.over, intervals=self.count, sample_frames=len(self.values),
            over_by_source66=dict(self.over_by_source),
        )
        for key in (
            "to_send_ms59",
            "since_prev_scan_ms59",
            "queue_ms47",
            "gc_ms59",
            "vision_and_target_ms",
            "yolo_ms",
            "detector_wait_ms63",
            "map_build_ms63",
            "cluster_ms63",
            "support_ms63",
            "reid_ms",
            "mot_ms",
            "flow_wait_ms66",
            "grid_ms59",
            "plan_ms47",
            "strips_ms59",
            "input_ms59",
            "hints_panel_ms59",
            "raw_ms59",
            "decode_ms59",
            "ack34_ms",
        ):
            v = [t[key] for t in self.values if t.get(key) is not None]
            result[key] = np.percentile(v, [50, 95]).round(3).tolist() if v else []
        return result
