"""Kinematic closed loop on synthetic, fully observed maps. No dynamics or SDK."""

import math
import numpy as np
from collections import Counter
from nav50 import Local
from grid50 import Scene, N, M, D, rot, wrap
from lattice50 import sweep

SCENES = {
    "open": ([], (2.8, 0)),
    "corner": ([(-0.6, 0.42, 1.35, 1.9)], (1.94, 1.78)),
    "mirror": ([(-0.6, -1.9, 1.35, -0.42)], (1.94, -1.78)),
    "slit": ([(1.0, 0.15, 1.35, 1.5), (1.0, -0.7, 1.35, -0.15)], (3.0, 0.0)),
    "back": ([(0.45, -0.55, 0.7, 0.55)], (2.55, 0.15)),
    "no_rear": ([(0.45, -0.55, 0.7, 0.55)], (2.55, 0.15)),
    "closed": ([(1.0, -5, 1.5, 5)], (2.6, 0.0)),
    "moving": ([], (1.8, 0.0)),
    "change": ([], (3.3, 0.0)),
}


def grid(boxes, p):
    q = np.arange(-M, M + 1) * D
    x = q[:, None] + p[0]
    y = q[None, :] + p[1]
    occ = np.zeros((N, N), bool)
    for a, b, c, d in boxes:
        occ |= (
            (x >= a - 0.02499)
            & (x <= c + 0.02499)
            & (y >= b - 0.02499)
            & (y <= d + 0.02499)
        )
    return occ


def simulate(name, max_steps=480):
    boxes, goal = SCENES[name]
    p = np.zeros(3)
    agent = Local()
    twist = np.zeros(3)
    log = []
    trail = []
    dt = 0.10
    for k in range(max_steps):
        t = k * dt
        if name == "change" and k >= 16:
            boxes = [(1.6, -0.30, 1.90, 0.52)]
        velocity = np.zeros(2)
        person = np.array(goal, dtype=float)
        if name == "moving":
            person += np.array([0.15, 0.04]) * min(6, t)
            if t < 6:
                velocity[:] = [0.15, 0.04]
        trail.append(person)
        history = np.array(trail[-80:]) - p[:2]
        if name == "slit":
            history = np.array([[x, 0] for x in np.linspace(0.5, 3, 40)]) - p[:2]
        s = Scene(grid(boxes, p), np.ones((N, N), bool), p[2], rear=name == "back")
        o = agent.decide(
            s, p, t, person - p[:2], velocity, history, twist, applied_forward=twist[0]
        )
        o.update(seq=k, pose=p.tolist(), t=t, boxes=boxes)
        log.append(o)
        if o["mode"] == "AT_DISTANCE":
            break
        if name in ("closed", "no_rear") and k >= 2:
            break
        if k > 12 and all(not any(b["cmd"]) for b in log[-10:]):
            break
        twist = np.array(o["cmd"])
        xy = np.zeros(2)
        samples = []
        for _ in range(6):
            xy += rot(p[2] + twist[2] * dt / 12) @ twist[:2] * dt / 6
            p[2] = wrap(p[2] + twist[2] * dt / 6)
            samples.append([*xy, p[2]])
        if sweep(s, np.array(samples)) != "CLEAR":
            o["mode"] = "CONTACT"
            break
        p[:2] += xy
    count = Counter(f["mode"] for f in log)
    result = dict(
        name=name,
        steps=len(log),
        result=log[-1]["mode"],
        actions=dict(count),
        end=p.round(3).tolist(),
        longest_pause=max(
            (
                len(list(g))
                for a, g in __import__("itertools").groupby(
                    log, key=lambda z: not any(z["cmd"])
                )
                if a
            ),
            default=0,
        ),
    )
    return result, log


if __name__ == "__main__":
    import json, sys

    for name in sys.argv[1:] or SCENES:
        result, log = simulate(name)
        print(result, flush=True)
        if __import__("os").environ.get("DEBUG50"):
            with open("qa650/" + name + ".json", "w") as out:
                json.dump(log, out)
