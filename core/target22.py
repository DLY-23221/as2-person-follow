"""Independent visual and range tracks of the user's patterned carton. No association by arrival order."""

from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
from path6 import floor_plane
from depth43 import TC, K


@lru_cache(maxsize=1)
def pattern():
    with np.load(Path(__file__).with_name("pattern22.npz"), allow_pickle=False) as ref:
        return ref["board"].copy()


def visual(image):
    # The printed dark/light grid inside the white rectangular border.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
    roi = gray[45:285, 142:498]
    best = None
    for width in (16, 18, 20, 22, 24, 26, 29, 32, 36, 40, 45):
        ref = pattern()
        h = round(ref.shape[0] * width / ref.shape[1])
        template = cv2.resize(ref, (width, h), interpolation=cv2.INTER_AREA)
        m = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(m)
        if best is None or score > best[0]:
            best = score, u + 142, v + 45, width, h
    score, u, v, w, h = best
    if score < 0.69 or gray[v : v + h, u : u + w].std() < 23:
        return None
    cx, cy = u + w / 2.0, v + h / 2.0
    # Horizontal observable increases to image right. Fit intercept and scale
    # independently of lag, without imposing the nominal camera extrinsics.
    return dict(
        signal=float((cx * 3 - K[0, 2]) / K[0, 0]), u=cx, v=cy, width=w, height=h, score=round(score, 4)
    )


def crop(xyz, dt):
    x, y, z = xyz.T
    keep = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(dt)
        & (x >= 0.0)
        & (x <= 3.0)
        & (abs(y) <= 1.6)
        & (z >= -0.85)
        & (z <= 1.6)
    )
    return xyz[keep].astype("f"), dt[keep].astype("f")


def plate(xyz, dt):
    # A dense front-facing plane. Require support across both axes.
    if len(xyz) < 80 or dt.shape != (len(xyz),):
        return None
    x, y, z = xyz.T
    floor = floor_plane(x, y, z)
    if floor is None:
        return None
    a, b, c = floor[0]
    h = z - (a * x + b * y + c)
    mask = (x >= 1.05) & (x <= 2.86) & (abs(y) < 1.22) & (h > 0.12) & (h < 1.35)
    x, y, h, t = (arr[mask] for arr in (x, y, h, dt))
    if len(x) < 60:
        return None
    # Search depth peaks. Score planar coverage; avoid following a person's
    # limbs/background as they cross behind the board.
    hist = np.bincount(np.floor(x * 100).astype(int), minlength=310)
    hist = np.convolve(hist, [1, 1, 1, 1, 1], mode="same")
    options = []
    for _ in range(7):
        i = int(np.argmax(hist))
        if hist[i] < 55:
            break
        hist[i - 8 : i + 9] = 0
        ids = np.flatnonzero(abs(x - (i + 0.5) * 0.01) < 0.047)
        order = ids[np.argsort(y[ids])]
        for j in np.split(order, np.flatnonzero(np.diff(y[order]) > 0.048) + 1):
            if len(j) < 55:
                continue
            yl, yr = np.percentile(y[j], [2, 98])
            zl, zh = np.percentile(h[j], [3, 97])
            width = float(yr - yl)
            if not (0.235 <= width <= 0.63 and 0.235 <= zh - zl <= 0.83):
                continue
            # Robustly reject non-planar samples around the operator.
            A = np.column_stack((y[j], h[j], np.ones(len(j))))
            good = np.ones(len(j), bool)
            for _ in range(3):
                coeff = np.linalg.lstsq(A[good], x[j][good], rcond=None)[0]
                good = np.abs(A @ coeff - x[j]) < 0.019
                if good.sum() < 48:
                    break
            if good.mean() < 0.66 or good.sum() < 48 or max(abs(coeff[:2])) > 0.34:
                continue
            k = j[good]
            lo, hi = np.percentile(y[k], [1.5, 98.5])
            bot, top = np.percentile(h[k], [3, 97])
            if not (0.235 <= hi - lo <= 0.63 and 0.22 <= top - bot <= 0.83):
                continue
            bins = np.histogram2d(y[k], h[k], bins=(6, 6), range=((lo, hi), (bot, top)))[0]
            if (bins > 0).sum() < 26:
                continue
            # If the same face is split by a scan boundary, select a single
            # contiguous sweep instead of averaging across the wrap.
            if np.ptp(t[k]) > 0.06:
                halves = [k[t[k] < -0.05], k[t[k] >= -0.05]]
                k = max(halves, key=len)
                if len(k) < 0.86 * good.sum():
                    continue
                lo, hi = np.percentile(y[k], [1.5, 98.5])
            if np.ptp(t[k]) > 0.055:
                continue
            xm = float(np.median(x[k]))
            ym = float((lo + hi) / 2)
            score = len(k) * xm**2 * good.mean() / (1 + abs(width - 0.39) * 4)
            options.append(
                (
                    score,
                    dict(
                        x=xm,
                        y=ym,
                        width=float(hi - lo),
                        height=float(top - bot),
                        signal=float((TC[1] - ym) / (xm - TC[0])),
                        points=len(k),
                        offset_s=float(np.median(t[k])),
                        span_ms=float(np.ptp(t[k]) * 1000),
                    ),
                )
            )
    if not options:
        return None
    options.sort(key=lambda a: -a[0])
    if any(s > 0.78 * options[0][0] and abs(o["y"] - options[0][1]["y"]) > 0.18 for s, o in options[1:]):
        return None
    return options[0][1]
