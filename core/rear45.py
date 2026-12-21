"""Review trailing support of an already collision-checked forward sweep."""

import math
import numpy as np
from path6 import MID, CELL
from limits6 import MAX_V, MOVING_W
from rear34 import excursion
from sweep16 import trajectory
from support24 import leading


def review(env, cfg, cmd, label, verdict, dist, twist):
    # This is a terrain-only review, never a replacement for plan() or the
    # independent command, front_clearance and collision tests.
    d = env.diag
    motion = d.get("short31")
    strip = (d.get("support21") or {}).get("corridor24")
    missing = verdict.get("missing31")
    if (
        label not in ("measured", "transition")
        or not strip
        or not motion
        or not missing
        or verdict["status"] != "UNKNOWN_GROUND"
        or verdict["hits"]
        or not d.get("registered")
        or d.get("pose_model") not in ("ODOM_DELTA_ASSUMED", "INTEGRATED_BODY_VELOCITY_ASSUMED")
        or motion["t"] != d.get("state_t")
        or missing["largest_missing_edge_x_m"] > 0
        or missing["largest_missing_map_x_m"] > 0
        or not 0 < cmd[0] <= MAX_V
        or cmd[1] != 0
        or abs(cmd[2]) > MOVING_W
    ):
        return False
    roi = np.s_[MID - 13 : MID + 13, MID - 10 : MID + 11]
    if env.down[roi].any() or env.weak[roi].any():
        return False
    net, short, off = strip["net"], motion["net"], strip["offset"]
    u, v, w = env.twist
    # Require forward odometry in both windows and an anchored strip of
    # continuously observed front floor. Do not authorize reverse or pivots.
    if (
        not np.isfinite([*off, *net, *short, u, v, w, *cmd, *twist]).all()
        or not 0 <= off[0] <= 2 * cfg.half_length
        or u < -0.04
        or abs(v) > 0.12
        or abs(w) > 0.22
        or any(not 0 <= r[0] <= 0.20 or abs(r[1]) > 0.04 or abs(r[2]) > 0.12 for r in (short, net))
    ):
        return False
    # Same short and long odometry bounds as rear34. Include the full
    # stopping time of the requested transition, not just the measured speed.
    horizon = cfg.latency + max(
        0.1,
        max(
            max(math.hypot(x, y) / cfg.decel, abs(z) / cfg.yaw_decel)
            for x, y, z in (env.twist, twist, short, net)
        )
        * 0.5,
    )
    end = max(-cfg.half_length, min(0, missing["largest_missing_edge_x_m"] + CELL / 2))
    drift = max(
        excursion(cfg, off, rate, dt, end)
        for rate, dt in ((env.twist, 0), (env.twist, 0.10), (short, horizon), (net, horizon))
    )
    verdict["rear45"] = {
        "drift_m": float(drift),
        "limit_m": cfg.clearance,
        "horizon_s": float(horizon),
        "front_checked": False,
    }
    if drift > cfg.clearance:
        return False
    poses, _, _ = trajectory(twist, cfg)
    ok = leading(cfg, poses, dist, {}, label)
    verdict["rear45"]["front_checked"] = bool(ok)
    return ok
