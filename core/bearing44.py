"""Bearing agreement in the camera-centred horizontal frame. All distances stay in base."""

import math
from collections import deque
from statistics import median

import numpy as np

from depth43 import R2MAX, RC, TC, D, K
from limits6 import number

MAX_ERROR = 9.0
REVIEW = ("RANGE_MISMATCH", "WIDE_DEPTH", "MIXED_DEPTH", "TWO_LAYERS")


def ray(u, v):
    # Invert exactly the monotone Brown radial branch used by depth43.project_pair.
    a = (u - K[0, 2]) / K[0, 0]
    b = (v - K[1, 2]) / K[1, 1]
    rd = math.hypot(a, b)
    lo, hi = 0.0, math.sqrt(R2MAX)

    def radial(r):
        s = r * r
        return r * (1 + s * (D[0] + s * D[1]))

    if not math.isfinite(rd):
        return None
    if rd > radial(hi):
        # R1's D1 folds the Brown branch inside the imager: in-frame pixels can
        # exceed the invertible radius. Clamp the undistorted radius at the fold
        # so the bearing stays monotone instead of returning None and freezing.
        if rd > 2.5:
            return None
        k = hi / rd
    else:
        for _ in range(25):
            r = (lo + hi) / 2
            if radial(r) < rd:
                lo = r
            else:
                hi = r
        k = (lo + hi) / (2 * rd) if rd else 1.0
    # Optical right/down/forward -> body forward/left/up, with camera pitch.
    x, y, _ = RC @ [a * k, b * k, 1.0]
    return math.degrees(math.atan2(y, x)) if x > 0 else None


def aim(box, mask=None):
    """Sample median per-row mask x, not the midpoint of two outstretched arms."""
    l, t, r, b = map(int, box)
    u, v = (l + r) * 0.5, (t + b) * 0.5
    source = "BOX"
    clipped = t < 3 or b >= 1078
    if mask is not None and mask.shape == (1080, 1920) and 0 <= l < r <= 1920 and 0 <= t < b <= 1080:
        y = np.linspace(t + 0.19 * (b - t), t + 0.76 * (b - t), 17).astype(int)
        m = mask[y, l:r] > 0
        counts = m.sum(axis=1)
        ok = counts > 0
        if ok.sum() >= len(y) // 2 + 1:
            ordered = np.cumsum(m[ok], axis=1) * 2
            left = (ordered >= counts[ok, None]).argmax(axis=1)
            right = (ordered > counts[ok, None]).argmax(axis=1)
            cols = (left + right) / 2
            u = float(l + np.median(cols) + 0.5)
            v = float(np.median(y[ok]))
            source = "TORSO"
    return dict(source=source, clipped=clipped, u=u, v=v, ray_deg=ray(u, v))


def compare(r):
    a = r.get("aim44")
    if a is None:
        a = aim(r["box"])
    # Only use the translation once: lidar has already been transformed into base.
    x, y = r["x_m"] - TC[0], r["y_m"] - TC[1]
    angle = a.get("ray_deg")
    if not number(angle) or x <= 0:
        return None
    lidar = math.degrees(math.atan2(y, x))
    return dict(
        vision_deg=angle,
        lidar_deg=lidar,
        delta_deg=angle - lidar,
        source=a["source"],
        clipped=a["clipped"],
    )


def aim_error(r):
    if "aim44" in r:
        return 960.0 - r["aim44"]["u"]
    b = r["box"]
    return 960.0 - (b[0] + b[2]) * 0.5


class Filter:
    """Per-task and per-ID. No averaging of depth, no historical authorization to advance."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.samples = deque(maxlen=3)
        self.good = None

    def smooth(self, r, pixel):
        if (
            not self.last
            or self.last[0] != (r["task"], r["target_id"])
            or self.last[1] + 1 != r["seq"]
            or not 0 < r["t_s"] - self.last[2] <= 0.165
        ):
            return pixel
        center = median([v for v, _ in list(self.samples)[-2:]] + [pixel])
        return pixel if pixel * center <= 0 else (pixel + center) * 0.5

    def update(self, r, p, goal):
        why = p["why"]
        now = r["t_s"]
        key = (r["task"], r["target_id"])
        seq = r["seq"]
        if (
            self.last is None
            or key != self.last[0]
            or seq != self.last[1] + 1
            or not 0 < now - self.last[2] <= 0.165
        ):
            self.reset()
        if not p["valid"] and why not in REVIEW:
            self.reset()
            return
        # Packet review also requires a valid scene. Never use non-track identity hints.
        if (
            not r["target_id"]
            or r["state"] != "TRACK"
            or r["identity_check"] not in ("SINGLE", "DISTINCT")
            or r["identity"].get("prior_id") != r["target_id"]
        ):
            self.reset()
            return
        self.last = (key, seq, now)
        delta = (r.get("bearing44") or {}).get("delta_deg")
        pixel = aim_error(r)
        self.samples.append((pixel, abs(delta) if number(delta) else None))
        errors = [e for _, e in self.samples if e is not None]
        center = median([v for v, _ in self.samples])
        # A target crossing the centre must never cause a turn in the previous direction.
        smooth = pixel if pixel * center <= 0 else (pixel + center) * 0.5
        note = r["review44"] = dict(
            samples=len(self.samples),
            current_px=pixel,
            filtered_px=smooth,
            median_abs_deg=median(errors) if errors else None,
        )
        if p["valid"]:
            if why != "AT_DISTANCE" and p["distance"] > goal + 0.055:
                self.good = (seq, now)
            else:
                self.good = None
            return
        if (
            not self.good
            or not 0 < now - self.good[1] <= 0.24
            or not 0 <= p["gap_ms"] <= 50
            or abs(pixel) <= 29
            or smooth * pixel <= 0
            or (r.get("aim44") or {}).get("source") != "TORSO"
            or r.get("review37") == "NEARER_LAYER"
            or r.get("CAD_Z90", {}).get("nearer37")
            or r.get("X_TEST", {}).get("nearer37")
        ):
            return
        if why == "RANGE_MISMATCH":
            if len(errors) != 3 or median(errors) > MAX_ERROR:
                return
        # A conservative current lower bound from BOTH projections. Never use
        # the previous torso distance to turn through a closer person.
        probes = [r.get(name, {}) for name in ("CAD_Z90", "X_TEST")]
        if any(not number(v.get("front44")) or v.get("torso_points", 0) < 25 for v in probes):
            return
        near = min(v["front44"] for v in probes)
        if near <= max(goal + 0.1, 1.23 if goal >= 1.5 else 0.86):
            return
        angle = r["aim44"].get("ray_deg")
        if not number(angle) or angle * pixel <= 0:
            return
        # Both projections must agree with the sign of the observed mask.
        dirs = [v.get("azimuth44") for v in probes]
        if any(not number(a) or a * pixel <= 0 for a in dirs):
            return
        if why != "RANGE_MISMATCH" and any(abs(a - angle) > MAX_ERROR for a in dirs):
            return
        if why == "RANGE_MISMATCH" and not any(abs(a - angle) <= MAX_ERROR for a in dirs):
            return
        note["turn_only"] = why
        p.update(
            valid=True,
            why="ALIGN_REVIEW",
            route="ROTATE_CLEAR",
            close24=goal < 1.5,
            cmd=[0.0, 0.0, math.copysign(0.07, pixel)],
            error_px=pixel,
            reach=0.0,
            yaw44=dict(ref=self.good[0], age=now - self.good[1], cause=why, front=near),
        )
