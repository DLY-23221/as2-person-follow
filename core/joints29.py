"""Try joint FK using host receipt time. No timestamp extrapolation or service calls."""

from collections import deque
import json
import numpy as np
from joint_rx29 import MOTOR_NAMES
from models14 import NAMES, JOINTS, JointSeries, link_poses, MODEL, pose, sdf

ORDER = [MOTOR_NAMES.index(n) for n in NAMES]
LIMITS = np.array([j["limit"] for j in JOINTS])


class MotionWindow(JointSeries):
    def __init__(self, rows):
        self.t = np.asarray([a["t"] for a in rows], float)
        self.q = np.asarray([a["q"] for a in rows], float)[:, ORDER]
        stamps = np.array([a["source_ns"] for a in rows], np.int64)
        ticks = np.array([a["tick"] for a in rows], np.int64)
        if (
            not np.isfinite(self.t).all()
            or not np.isfinite(self.q).all()
            or (self.q < LIMITS[:, 0]).any()
            or (self.q > LIMITS[:, 1]).any()
        ):
            raise ValueError("JOINT_RANGE")
        publishers = {a["publisher"] for a in rows}
        if len(publishers) != 1 or min(publishers) <= 0 or stamps.min() <= 0:
            raise ValueError("JOINT_SOURCE")
        # Same 35 ms limit as JointSeries. Source clocks only check gaps,
        # their epoch is independent of the LiDAR hardware time.
        for dt in (np.diff(self.t), np.diff(ticks) * 0.001, np.diff(stamps) * 1e-9):
            if (dt <= 0).any() or (dt > 0.035).any():
                raise ValueError("JOINT_CLOCK")


def matched(points, dt, end, series):
    # Same rounded millisecond sampling and exact signed distance as moving_parts.
    # Use swept bounding boxes to avoid 28 full point-cloud transforms.
    offsets, index = np.unique(np.rint(dt * 1000).astype(int), return_inverse=True)
    index = index.ravel()
    transforms = link_poses(series.sample(end + offsets * 0.001))
    hit = np.zeros(len(points), bool)
    region = np.flatnonzero((abs(points) < [0.76, 0.70, 0.63]).all(axis=1))
    xyz = points[region]
    for name, (t, rot) in transforms.items():
        shapes = MODEL["collisions"][name]
        if name == "base_link" or not shapes:
            continue
        boxes = []
        for shape in shapes:
            c, R = pose(shape["pose"])
            size = shape["size"]
            if shape["kind"] == "sphere":
                half = np.repeat(size[0], 3)
            elif shape["kind"] == "box":
                half = np.array(size) * 0.5
            else:
                half = np.array([size[0], size[0], size[1] * 0.5])
            centers = t + rot @ c
            extents = abs(rot @ R) @ half
            boxes.extend([centers - extents, centers + extents])
        corners = np.vstack(boxes)
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        cand = region[
            (xyz[:, 0] >= lo[0])
            & (xyz[:, 0] <= hi[0])
            & (xyz[:, 1] >= lo[1])
            & (xyz[:, 1] <= hi[1])
            & (xyz[:, 2] >= lo[2])
            & (xyz[:, 2] <= hi[2])
        ]
        if len(cand):
            ids = index[cand]
            local = np.einsum("ni,nij->nj", points[cand] - t[ids], rot[ids])
            for shape in shapes:
                hit[cand] |= sdf(local, shape) <= 0
    return hit


class Reader:
    def __init__(self, folder):
        self.path = folder / "joint_state29.jsonl"
        self.offset = 0
        self.samples = deque(maxlen=128)

    def scan(self, raw, dt, tc):
        note = dict(status="NO_JOINTS", time_basis="HOST_RX_APPROX", matches=0, left_cell=0)
        try:
            if not self.path.exists():
                return None, note
            with self.path.open("rb") as f:
                f.seek(self.offset)
                for l in f:
                    if not l.endswith(b"\n"):
                        break
                    self.offset += len(l)
                    self.samples.append(json.loads(l))
            a = list(self.samples)
            if len(a) < 2:
                return None, note
            t0 = tc + float(np.rint(dt.min() * 1000)) * 0.001
            i = max(0, next((k for k, v in enumerate(a) if v["t"] >= t0), len(a)) - 1)
            j = next((k for k, v in enumerate(a) if v["t"] >= tc), len(a))
            if j >= len(a) or i >= j or a[i]["t"] > t0:
                note["status"] = "NO_COVERAGE"
                return None, note
            series = MotionWindow(a[i : j + 1])
            mask = matched(raw, dt, tc, series)
            near = raw[mask]
            note.update(
                status="OK",
                samples=j - i + 1,
                max_gap_ms=round(np.diff(series.t).max() * 1000, 3),
                matches=int(mask.sum()),
                left_cell=int(((abs(near[:, 0] - 0.4) <= 0.025) & (abs(near[:, 1] - 0.05) <= 0.025)).sum()),
            )
            return mask, note
        except (ValueError, OSError, TypeError, IndexError, KeyError, OverflowError) as exc:
            self.samples.clear()
            note["status"] = str(exc) if str(exc).startswith("JOINT_") else "INVALID_JOINTS"
            return None, note
