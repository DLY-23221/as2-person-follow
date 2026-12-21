"""Estimate horizontal feedback and forward overrun. Offline, no SDK."""

from bisect import bisect_right
import json, math
import numpy as np
from limits6 import FB_MAX, MAX_SPEED_XY


def stats(values):
    if not values:
        return {"n": 0}
    a, b, c = np.percentile(values, [50, 95, 100])
    return dict(
        n=len(values), median=round(float(a), 5), p95=round(float(b), 5), maximum=round(float(c), 5)
    )


def report(events, states):
    times = [s["t"] for s in states]

    def pos(s):
        return np.array(s["position"][:2], float)

    moves = []
    stop = None
    intervals = []
    skip = 0
    for e in events:
        if e["event"] == "MOVE" and e.get("code") == 0:
            if stop:
                skip += 1
                moves = []
                stop = None
            moves.append(e)
        elif e["event"] == "STOP":
            if not e.get("acknowledged") or not moves:
                skip += 1
                moves = []
                stop = None
            else:
                stop = e
        elif e["event"] == "QUIET" and stop:
            a = stop.get("request_t", stop["t"])
            b = e["t"]
            i = bisect_right(times, a)
            j = bisect_right(times, b)
            data = states[i - 1 : j]
            if (
                i == 0
                or i >= j
                or b - data[-1]["t"] > FB_MAX
                or any(
                    not 0 < y["t"] - x["t"] <= FB_MAX
                    or x.get("error")
                    or y.get("error")
                    or np.linalg.norm(pos(y) - pos(x)) > 0.14
                    for x, y in zip(data, data[1:])
                )
            ):
                skip += 1
                moves = []
                stop = None
                continue
            s = data[0]
            h = s["heading"]
            alpha = (a - s["t"]) / (data[1]["t"] - s["t"])
            origin = pos(s) + alpha * (pos(data[1]) - pos(s))
            delta = np.array([pos(q) - origin for q in data[1:]])
            along = delta @ np.array([math.cos(h), math.sin(h)])
            delta_xy = np.linalg.norm(delta, axis=1)
            points = states[bisect_right(times, moves[0]["t"]) : j]
            steady = [q for q in points if a - 0.5 <= q["t"] <= a]
            steady_span = steady[-1]["t"] - steady[0]["t"] if steady else 0.0
            approach = None
            if steady_span > 0:
                change = pos(steady[-1]) - pos(steady[0])
                approach = round(float(change @ np.array([math.cos(h), math.sin(h)]) / steady_span), 5)
            intervals.append(
                dict(
                    seq=stop["seq"],
                    pre_stop_odom_forward_mps=approach,
                    pre_stop_span_s=round(steady_span, 4),
                    pre_stop_feedback_mps=stats([q["speed"] for q in steady]),
                    post_request_peak_mps=max(q["speed"] for q in data[1:]),
                    reason=stop["why"],
                    basis="request" if "request_t" in stop else "ack",
                    commanded_s=round(a - moves[0]["t"], 4),
                    last_cmd_x=round(moves[-1]["cmd"][0], 4),
                    max_cmd_x=round(max(m["cmd"][0] for m in moves), 4),
                    max_cmd_yaw=round(max(abs(m["cmd"][2]) for m in moves), 4),
                    peak_feedback=max(q["speed"] for q in points),
                    max_forward_m=round(float(max(0, along.max())), 5),
                    max_offset_m=round(float(delta_xy.max()), 5),
                    confirm_s=round(b - a, 4),
                    last_speed=s["speed"],
                    stop_call_ms=stop.get("rpc_ms"),
                    sample_gap_ms=round(1000 * max(y["t"] - x["t"] for x, y in zip(data, data[1:])), 2),
                )
            )
            moves = []
            stop = None
    return dict(
        incomplete=skip + int(bool(stop or moves)),
        feedback_mps=stats([q["speed"] for q in states]),
        sample_count=len(states),
        intervals=intervals,
        completed_brake_samples=sum(
            r["basis"] == "request" and r["reason"] == "BRAKE_SAMPLE" for r in intervals
        ),
        **{
            k: stats([r[k] for r in intervals])
            for k in ["max_forward_m", "max_offset_m", "confirm_s", "max_cmd_x", "peak_feedback"]
        },
    )


def from_dir(out):
    def rows(name):
        with (out / (name + ".jsonl")).open() as f:
            return [json.loads(line) for line in f]

    return report(rows("drive_events"), rows("sport_state"))


def target_profile(p):
    # What-if calculation only. Never an accepted velocity packet.
    if not p.get("valid") or p.get("cmd", [0])[0] <= 0:
        return None
    d = p["distance"]
    gap = max(0.0, d - p["goal"] - 0.055)
    cap = 0.30 if d < 1.5 else 0.90

    # Distance for latency and deceleration down to the next speed stage.
    def approach(vend, space):
        return max(vend, math.sqrt((0.4 * 0.32) ** 2 + vend**2 + 2 * 0.32 * max(0, space)) - 0.4 * 0.32)

    v = min(cap, approach(0.0, gap))
    if d >= 1.5:
        v = min(v, approach(0.30, d - 1.5))
    return dict(
        ceiling=cap,
        study_v=round(v, 4),
        assumed_10hz_9_intervals_m=round(0.9 * v, 4),
        with_delay_and_braking_m=round(1.3 * v + v * v / (2 * 0.8), 4),
        existing_probe_m=p.get("reach"),
        above_feedback=v > MAX_SPEED_XY,
        simulation_only=True,
    )
