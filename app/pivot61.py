"""Short, zero-translation reorientation. Never creates reverse clearance."""

import math
import numpy as np
from dataclasses import replace
from grid50 import wrap, rot, B, D, L
from sweep16 import trajectory


def near(s):
    hits = s.hits
    bulk = getattr(s, "bulk", None)
    if len(hits) and bulk is not None and bulk.any():
        idx = s.cells(hits)
        ok = np.ones(len(hits), bool)
        valid = ((idx >= 0) & (idx < bulk.shape[0])).all(axis=1)
        ok[valid] = ~bulk[tuple(idx[valid].T)]
        hits = hits[ok]
    return hits[(np.abs(hits) < 0.57).all(axis=1)]


def free(points, poses, pad):
    """Full 5 cm occupied squares projected onto both body axes.
    pad bounds corner travel to the nearest sample, including endpoints.
    """
    if not np.isfinite(poses).all() or not np.isfinite(points).all():
        return False
    if not len(points):
        return True
    a = poses[:, 2, None]
    c, s = np.cos(a), np.sin(a)
    x = points[:, 0] - poses[:, 0, None]
    y = points[:, 1] - poses[:, 1, None]
    margin = 0.5 * D * (abs(c) + abs(s)) + pad + 1.0e-9
    return not (
        (abs(c * x + s * y) <= L + margin) & (abs(c * y - s * x) <= B + margin)
    ).any()


def braking(scene, tw, limits):
    # Zero commanded translation; measured drift and intermediate twists
    # are checked with their actual velocities and full braking horizon.
    poses, pad, _ = trajectory(tw, replace(limits, max_step=0.002))
    poses[:, :2] = poses[:, :2] @ rot(scene.yaw).T
    poses[:, 2] += scene.yaw
    return free(near(scene), poses, pad)


def check(s, delta, g):
    n = max(2, math.ceil(abs(delta) / 0.004))
    a = np.linspace(s.yaw, s.yaw + delta, n + 1)
    path = np.column_stack([a * 0, a * 0, a])
    pad = math.hypot(L, B) * abs(delta) / (2 * n)
    if not free(near(s), path, pad):
        return "OCCUPIED"
    # Second coordinate system: exact original sensor cells, including
    # warnings that did not enter the planning costmap.
    for key in ("occ", "weak", "drops"):
        v = np.asarray(g.get(key, []), float).reshape(-1, 2) * D
        v = v[(abs(v) < 0.55).all(axis=1)]
        if not free(v @ rot(s.yaw).T, path, pad):
            return "LIVE_" + key.upper()
    return "CLEAR"


class Reorient:
    def __init__(self):
        self.anchor = None
        self.sign = None
        self.started = None

    def consider(self, r, s, o, p, binding, goal):
        if self.anchor and (
            self.anchor[0] != binding
            or np.linalg.norm(p[:2] - self.anchor[1][:2]) > 0.22
        ):
            self.anchor = self.sign = self.started = None
        trigger = o["mode"]
        if trigger not in {
            "PREPARE_BACKUP",
            "START_OVERLAP",
            "REPLAN_REQUIRED",
            "EXIT_SWEEP_BLOCKED",
            "NO_EXIT",
            "NO_VERIFIED_EXIT",
            "NO_REAR_COVERAGE",
        } and not trigger.endswith("_NO_REAR"):
            return
        if not (
            r.get("state") == "TRACK"
            and r.get("status") == "OK"
            and r.get("identity_check") in ("DISTINCT", "SINGLE")
            and o.get("person")
            and r.get("path", {}).get("registered")
            and not r["path"]["map47"].get("reset")
            and r.get("gap_ms") is not None
            and 0 <= r["gap_ms"] <= 50
        ):
            return
        xy = o["person"]
        if math.hypot(*xy) <= goal + 0.1:
            return
        log = o["turn61"] = dict(
            trigger=trigger, reason="CHECK", rear=(r.get("rear58") or {}).get("reason")
        )

        def reject(why):
            log["reason"] = why

        v = np.asarray(r["path"]["twist"], float)
        if not np.isfinite(v).all() or np.linalg.norm(v[:2]) > 0.04 or abs(v[2]) > 0.30:
            return reject("SETTLE")
        raw = (r.get("strips57") or {}).get("rear") or {}
        if (
            raw.get("raw_ok58") is not True
            or raw.get("stamp58") != r["path"]["scan_ns"]
        ):
            return reject("REAR_SCAN")
        # Recheck rear evidence even if no straight path was available.
        for c in r["path"]["evidence19"]["clusters"]:
            if any(-10 <= x <= -7 and abs(y) <= 7 for x, y in c["cells"]):
                return reject("REAR_CLUSTER")
        if self.anchor:
            if self.started is None and self.sign * r.get("applied_turn61", 0) > 0:
                self.started = r["t_s"]
            if self.started is not None and r["t_s"] - self.started >= 4.0:
                self.anchor = self.sign = self.started = None
                return reject("REPLAN")
            if abs(wrap(p[2] - self.anchor[1][2])) >= 0.24:
                return reject("REPLAN")
        bearing = math.atan2(xy[1], xy[0])
        extent = min(0.24, max(0.10, abs(bearing)))
        if self.anchor:
            extent = min(extent, 0.28 - abs(wrap(p[2] - self.anchor[1][2])))
        # Compare both sides and demand a useful outcome. No oscillation at
        # the same location. Do not turn away from the person just to move.
        options = []
        for sign, label in ((1, "left"), (-1, "right")):
            delta = sign * extent
            reason = check(s, delta, getattr(s, "live_grid62", r["map17"]))
            log[label] = reason
            if reason != "CLEAR" or (self.sign and self.sign != sign):
                continue
            if abs(wrap(bearing - delta)) >= abs(bearing):
                continue
            if abs(v[2]) > 0.04 and v[2] * sign < 0:
                continue
            options.append((abs(wrap(bearing - delta)), sign))
        if not options:
            return reject("NO_USEFUL_ARC")
        sign = min(options)[1]
        if not self.anchor:
            self.anchor = (binding, p.copy(), r["t_s"])
            self.sign = sign
        log.update(reason="PIVOT", delta_rad=round(sign * extent, 4))
        o.update(
            mode="PIVOT",
            cmd=[0.0, 0.0, sign * 0.12],
            width56_m=2 * B,
            route=[[0.0, 0.0], [0.0, 0.0]],
            recovery57="REORIENT61",
        )
        o.pop("attempt60", None)
        o["alternative"] = []
