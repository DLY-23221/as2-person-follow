"""Re-evaluate missing support on rear edges only, in the observed corridor frame."""

import math
import numpy as np
from path6 import MID, CELL
from support24 import leading


def excursion(cfg, offset, velocity, h, end):
    # Rear half missing strip x in [-L,end]. Side extrema are at its endpoints.
    # Bound translation by the tangent and arc error, and keep the sign
    # of rear corner rotation. Linear envelopes are convex over [0,h].
    dx, dy, da = offset
    u, v, w = velocity
    c, s = math.cos(da), math.sin(da)
    x = dx + h * (c * u - s * v)
    y = dy + h * (s * u + c * v)
    theta = da + h * w
    L = cfg.half_length
    arc = 0.5 * h * h * math.hypot(u, v) * abs(w)
    # abs(sin(theta)-theta) <= abs(theta)^3/6
    return (
        max(
            max(abs(y + end * theta), abs(y - L * theta)) + L * abs(theta) ** 3 / 6,
            -x + cfg.half_width * abs(theta),
        )
        + arc
    )


def covered(env, cfg, cmd, label, verdict, dist):
    diag = env.diag
    info = diag.get("support21", {}).get("corridor24")
    short = diag.get("short31")
    gap = verdict.get("missing31")
    if (
        verdict["status"] != "UNKNOWN_GROUND"
        or verdict["hits"]
        or not gap
        or gap.get("largest_missing_edge_x_m", 1) > 0
        or gap.get("largest_missing_map_x_m", 1) > 0
        or label not in ("measured", "transition")
        or not 0 < cmd[0] <= 0.12
        or cmd[1] != 0
        or abs(cmd[2]) > 0.09
        or not info
        or not short
        or not diag.get("registered")
        or diag.get("pose_model") != "ODOM_DELTA_ASSUMED"
        or short["t"] != diag.get("state_t")
    ):
        return False
    roi = np.s_[MID - 11 : MID + 13, MID - 8 : MID + 9]
    if env.down[roi].any() or env.weak[roi].any():
        return False
    u, v, w = env.twist
    net = info["net"]
    recent = short["net"]
    offset = info["offset"]
    if not np.isfinite([*net, *recent, *offset, u, v, w]).all():
        return False
    if (
        u < -0.04
        or abs(v) > 0.12
        or abs(w) > 0.22
        or offset[0] < 0
        or not 0 <= net[0] <= 0.20
        or not 0 <= recent[0] <= 0.20
        or abs(net[1]) > 0.04
        or abs(net[2]) > 0.12
        or abs(recent[2]) > 0.12
    ):
        return False
    # The full collision sweep and leading strip still use raw feedback.
    # For the trailing edge test the instantaneous sway over one sample,
    # and both odometry windows over at least the full stopping horizon.
    horizon = max(
        cfg.latency + 0.10, cfg.latency + 0.5 * max(math.hypot(u, v) / cfg.decel, abs(w) / cfg.yaw_decel)
    )
    # Include the entire grid cell on the leading boundary of the missing strip.
    end = max(-cfg.half_length, min(0, gap["largest_missing_edge_x_m"] + CELL / 2))
    margin = max(
        excursion(cfg, offset, rate, h, end)
        for rate, h in ((env.twist, 0), (env.twist, 0.10), (net, horizon), (recent, horizon))
    )
    info.setdefault("margin34_m", {})[label] = float(margin)
    return margin <= cfg.clearance and leading(cfg, verdict["poses"], dist, info, label)
