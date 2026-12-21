"""Synthetic end-to-end motion packet check with an ideal visible target.
Full-map occupancy is supplied, not reconstructed raw lidar. The second
case deliberately saturates the calibration boundary during a hard turn.
No SDK, descriptors, API, robot or real hardware timing.
"""

import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(root / "core"), str(root)]
from follow56 import Follow
from follow17 import Map, MID
from path6 import N
from person6 import settings
from drive56 import verified
from checks6 import make_row
from grid50 import rot
import numpy as np
from collections import Counter
from math import atan2, hypot, degrees
from bearing44 import ray, TC

rays = [(ray(u, 325), u) for u in range(70, 1851)]
angles, cols = zip(*sorted((a, u) for a, u in rays if a is not None))


def walk(box, goal):
    c = Follow(settings(), 0.86)
    p = np.zeros(3)
    tw = np.zeros(3)
    q = np.arange(-MID, MID + 1) * 0.05
    uv = np.array(np.meshgrid(q, q, indexing="ij")).reshape(2, -1).T
    floor50 = uv[np.linalg.norm(uv, axis=1) < 3] / 0.05
    h = Counter()
    offset_max = 0
    for k in range(1, 262):
        xy = (goal - p[:2]) @ rot(p[2])
        d = hypot(*xy)
        px = 960 - round(
            float(np.interp(degrees(atan2(xy[1] - TC[1], xy[0] - TC[0])), angles, cols))
        )
        r = make_row(k, d=d, px=px)
        r.update(
            x_m=float(xy[0]), y_m=float(xy[1]), bearing_deg=degrees(atan2(xy[1], xy[0]))
        )
        wc = uv @ rot(p[2]).T + p[:2]
        x, y = wc.T
        a, b, l, u = box
        occ = (
            (x >= a - 0.025) & (y >= b - 0.025) & (x <= l + 0.025) & (y <= u + 0.025)
        ).reshape(N, N)
        cells = (np.argwhere(occ) - MID).tolist()
        ev = dict(
            confirmed=cells,
            clusters=[
                dict(
                    cells=cells,
                    points=500,
                    count=10,
                    sign=1,
                    centre_mm=[1000, 10, 350],
                    kind42="BULK",
                    decision="CONFIRMED",
                )
            ],
        )
        r["path"] = dict(
            registered=True,
            strict32=True,
            map47=dict(epoch=1),
            odom30=p.tolist(),
            scan_ns=r["stamp_ns"],
            evidence19=ev,
            twist=tw.tolist(),
        )
        g = Map(~occ, occ, tw, r["path"], np.zeros_like(occ), np.zeros_like(occ))
        r["map17"] = dict(floor=[], floor50=floor50, weak=[], drops=[])
        m = c.step(r, g)
        if m["valid"]:
            assert verified(dict(m, t=k / 10)), m
        if any(m["cmd"]):
            assert m["corridor38"]["width_m"] >= 0.42
            offset_max = max(offset_max, abs(px))
        h[m["why"]] += 1
        if k % 20 == 1 or (not m["valid"] and k % 5 == 2):
            print(
                k,
                p.round(3),
                px,
                m["why"],
                m["cmd"],
                r["nav50"].get("mode"),
                r["sweep17"]["status"],
                r["sweep17"].get("hit_xy_m"),
                flush=True,
            )
        tw = np.array(m["cmd"])
        if m["why"] == "AT_DISTANCE":
            break
        for j in range(5):
            p[:2] += rot(p[2] + tw[2] * 0.01) @ tw[:2] * 0.02
            p[2] += tw[2] * 0.02
            # Independent separating-axis check at 20 ms intervals.
            basis = rot(p[2])
            delta = p[:2] - [(a + l) * 0.5, (b + u) * 0.5]
            axes = np.vstack((np.eye(2), basis.T))
            radii = abs(axes) @ np.array([(l - a) * 0.5, (u - b) * 0.5]) + abs(
                axes @ basis
            ) @ np.array([0.40, 0.21])
            assert (abs(axes @ delta) > radii).any(), p
    print(h, "end", p.round(3), "max pixel offset while commanded", offset_max)
    return h, p, offset_max


if __name__ == "__main__":
    h, p, px = walk((1.86, 0.0, 2.20, 0.45), np.array([3.20, 0.34]))
    assert h["AT_DISTANCE"] and p[0] > 2.2 and px > 338
    h, p, px = walk((-0.6, 0.42, 1.35, 1.9), np.array([1.94, 1.78]))
    assert h["RANGE_MISMATCH"] > 0 and not h["AT_DISTANCE"]
