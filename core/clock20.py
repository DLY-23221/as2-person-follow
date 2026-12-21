"""Use receive time vs device *intervals*. Epochs need not be the same."""

import numpy as np
from collections import deque


def drift(rx, ns):
    t = np.asarray(rx, float)
    v = np.asarray(ns, np.int64)
    x = (v - v[0]) * 1.0e-9
    if (
        v[0] <= 0
        or x[-1] < 1.75
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(x) <= 0)
    ):
        return None
    # Check for discontinuities before fitting. A step cannot be treated as drift.
    y = (t - t[0]) - x
    if np.max(np.abs(np.diff(y))) > 0.015:
        return None
    lag = round(len(x) * 0.68)
    slope = float(np.median((y[lag:] - y[:-lag]) / (x[lag:] - x[:-lag])))
    residual = y - x * slope
    if abs(slope) > 0.032 or np.ptp(residual) > 0.022:
        return None
    return slope


class Clock:
    def __init__(self):
        self.cloud = deque(maxlen=24)
        self.note = {}

    def add(self, t, ns):
        if not ns or (
            self.cloud
            and (
                ns <= self.cloud[-1][1]
                or not 0.04 < t - self.cloud[-1][0] < 0.165
                or not 40_000_000 <= ns - self.cloud[-1][1] <= 165_000_000
            )
        ):
            self.cloud.clear()
        if ns and ns > 0:
            self.cloud.append((t, ns))

    def rate(self, states):
        self.note = {"mode": "OFFSET"}
        if len(self.cloud) < 20 or len(states) < 40:
            return 1.0
        a = drift([q["t"] for q in states], [q["source_ns"] for q in states])
        b = drift(*zip(*self.cloud))
        self.note.update(state_rate=a, cloud_rate=b)
        if a is None or b is None or abs(a - b) > 0.006 or min(abs(a), abs(b)) < 0.004 or a * b <= 0:
            return 1.0
        self.note.update(mode="SHARED_RATE")
        return 1.0 + 0.5 * (a + b)
