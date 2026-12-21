"""Evidence for an isolated speed spike at the start of a straight brake trial."""

import numpy as np
from limits6 import check_state


def short_motion(states):
    # Last three packets, ending at the actual state used in this sweep. No future samples.
    from support24 import relative

    if len(states) < 3:
        return None
    rows = list(states)[-3:]
    try:
        if any(check_state(s, s["t"]) != "OK" for s in rows):
            return None
        dt = np.diff([s["t"] for s in rows])
        src = np.diff([s["source_ns"] for s in rows]) * 1.0e-9
        if not all(np.all((t > 0) & (t <= 0.10)) for t in (dt, src)):
            return None
        poses = np.asarray([[*s["position"][:2], s["heading"]] for s in rows], float)
        vel = np.asarray([s["velocity"][:2] for s in rows], float)
        if (
            poses.shape != (3, 3)
            or vel.shape != (3, 2)
            or not np.isfinite(poses).all()
            or not np.isfinite(vel).all()
        ):
            return None
        # Express both displacements in the current body frame.
        net = -relative(poses[0], poses[-1]) / dt.sum()
        return dict(t=rows[-1]["t"], window_s=float(dt.sum()), net=net.tolist(), velocity=vel.tolist())
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def review(env, cfg, command, brake_test, missing, info):
    from path6 import MID

    short = env.diag.get("short31")
    if (
        not short
        or brake_test not in (0.12, 0.20)
        or command[2] != 0
        or not missing
        or missing.get("largest_missing_edge_x_m", 1) > 0
        or short["t"] != env.diag.get("state_t")
        or np.linalg.norm(info["offset"][:2]) > cfg.clearance
    ):
        return None
    region = np.s_[MID - 12 : MID + 13, MID - 10 : MID + 11]
    if env.weak[region].any() or env.down[region].any():
        return None
    u, v, _ = env.twist
    sx, sy, sw = short["net"]
    x, y, _ = info["net"]
    prev = np.asarray(short["velocity"])
    if (
        not np.isfinite([sx, sy, sw]).all()
        or not np.array_equal(prev[-1], [u, v])
        or not -0.015 <= sx <= 0.20
        or abs(sy) > 0.04
        or abs(sw) > 0.12
    ):
        return None
    # Both position histories must contradict the offending velocity component.
    # A repeated spike, static/zero odometry, or motion in the same direction fails.
    if u < -0.04 and (x <= 0 or sx <= 0 or (prev[:-1, 0] < -0.04).any()):
        return None
    if abs(v) > 0.12 and (y * v >= 0 or sy * v >= 0 or (abs(prev[:-1, 1]) > 0.12).any()):
        return None
    return short["net"]
