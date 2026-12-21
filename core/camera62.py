"""AS2 RGB cross-check. Pixel evidence can retain a return, never turn occupied into free."""

from __future__ import annotations

import numpy as np
from depth43 import project_pair, ROT, TL

# COCO classes in the project's YOLO11s-seg weights. Only person enters BoT-SORT.
CLASSES = [0, 1, 13, 15, 16, 24, 25, 26, 28, 32, 39, 56, 57, 58, 60]


def pixels(x, y, h, plane):
    a, b, c = plane
    base = np.column_stack((x, y, a * x + b * y + c + h))
    ids, _, uv, _ = project_pair((base - TL) @ ROT["CAD_Z90"])
    good = ((uv >= 0) & (uv < [1920, 1080])).all(axis=1)
    return ids[good], uv[good]


def ground_path(plane, heading=0.0):
    d = np.arange(0.54, 1.601, 0.01)
    ids, uv = pixels(d * np.cos(heading), d * np.sin(heading), 0.0, plane)
    return (round(float(d[ids[0]]), 2) if len(ids) else None), uv


def confirm(x, y, h, plane, before, after, drop, segments):
    """Apply current-frame positive RGB evidence to the proposed subtraction.

    Statistics refer to original LiDAR points in a bounded forward strip, not the
    entire 360 degree grid. No image, masks, or point list go to the report.
    """
    origin, _ = ground_path(plane)
    ix = np.flatnonzero((before | drop) & (x > 0) & (x <= 1.60) & (np.abs(y) <= 0.54))
    proj, uv = pixels(x[ix], y[ix], h[ix], plane)
    src = ix[proj]
    match = np.zeros(len(src), bool)
    support = {}
    if segments is not None and len(src):
        u, v = uv.T
        for name, mask in segments:
            hit = mask[v, u] > 0
            if hit.any():
                match |= hit
                support[name] = support.get(name, 0) + int(hit.sum())
    restore = src[match & before[src] & ~after[src]]
    if len(restore):
        after = after.copy()
        after[restore] = True
    used = after[src] | drop[src]
    info = dict(
        state=(
            "NO_RGB"
            if segments is None
            else "NO_CANDIDATES"
            if not len(ix)
            else "OUTSIDE_PROJECTION"
            if not len(src)
            else "MASK_OVERLAP"
            if match.any()
            else "NO_MASK_OVERLAP"
        ),
        center_floor_start_m=origin,
        candidates=len(ix),
        projected=len(src),
        overlap=int(match.sum()),
        kept_by_rgb=len(restore),
        retained_projected=int(used.sum()),
        support=support,
    )
    return after, info, (src[used], uv[used], match[used])


def overlay_points(data, x, y, occ, indices):
    """One real projected point per display tile. Prefer matches if several coincide."""
    src, uv, overlap = data
    keep = occ[indices(x[src], y[src])]
    layers = []
    for match in (False, True):
        pts = uv[keep & (overlap == match)]
        if len(pts):
            _, ids = np.unique((pts[:, 1] // 18) * 128 + pts[:, 0] // 18, return_index=True)
            if len(ids) > 160:
                ids = ids[np.linspace(0, len(ids) - 1, 160, dtype=int)]
            pts = pts[ids]
        layers.append(pts)
    return layers
