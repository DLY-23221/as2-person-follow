"""Projection in the robot base frame. Distances in metres, angles in radians."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Estimate:
    x: float
    y: float
    support: int

    @property
    def distance(self):
        return math.hypot(self.x, self.y)

    @property
    def bearing(self):
        return math.atan2(self.y, self.x)


def rotation(m):
    m = np.asarray(m, dtype=float)
    if (
        m.shape != (3, 3)
        or not np.allclose(m.T @ m, np.eye(3), atol=2e-5)
        or not np.isclose(np.linalg.det(m), 1, atol=2e-5)
    ):
        raise ValueError("Expected a right-handed rotation")
    return m


def vector(v):
    v = np.asarray(v, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Invalid translation")
    return v


def transform(raw, c):
    return raw @ rotation(c["R_base_lidar"]).T + vector(c["t_base_lidar"])


class Fusion:
    def __init__(self, cfg):
        c = cfg["calibration"]
        self.cfg = cfg["fusion"]
        self.cal = c
        self.size = tuple(c["size"])
        self.k = np.array(c["K"], dtype=np.float64)
        self.d = np.array(c["D"], dtype=np.float64)
        if (
            self.k.shape != (3, 3)
            or self.k[0, 0] <= 0
            or self.k[1, 1] <= 0
            or self.d.size not in (4, 5, 8)
            or not np.isfinite(self.k).all()
            or not np.isfinite(self.d).all()
        ):
            raise ValueError("Invalid camera parameters")
        self.r = rotation(c["R_base_optical"])
        self.t = vector(c["t_base_optical"])
        self.last = None

    def project(self, raw):
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise ValueError("Expected Nx3 lidar points")
        base = transform(raw[np.isfinite(raw).all(axis=1)], self.cal)
        # p_base = R_base_optical @ p_optical + t_base_optical (column notation)
        cam = (base - self.t) @ self.r
        lo, hi = self.cfg["range_m"]
        valid = (
            (cam[:, 2] > 0.15)
            & (base[:, 0] > 0)
            & (np.linalg.norm(base[:, :2], axis=1) >= lo)
            & (np.linalg.norm(base[:, :2], axis=1) <= hi)
        )
        # Reject wild rays before evaluating radial distortion.
        valid &= (np.abs(cam[:, 0]) < 2.1 * cam[:, 2]) & (np.abs(cam[:, 1]) < 1.25 * cam[:, 2])
        if not np.any(valid):
            return base, np.empty((0, 2), int), np.empty((0, 3))
        pts = cam[valid]
        uv = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), self.k, self.d)[0].reshape(-1, 2)
        uv = np.rint(uv).astype(np.int32)
        w, h = self.size
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return base, uv[inside], base[valid][inside]

    def locate(self, person, uv, points, stamp):
        if person is None or person.mask is None or not len(uv):
            return None, "NO_MASK_OR_POINTS"
        if person.mask.shape != self.size[::-1]:
            return None, "SIZE_MISMATCH"
        x, y, u, v = person.box
        inner = cv2.erode(person.mask.astype("uint8"), np.ones((5, 5), "uint8"))
        keep = (
            (inner[uv[:, 1], uv[:, 0]] > 0)
            & (uv[:, 1] >= y + 0.20 * (v - y))
            & (uv[:, 1] < y + 0.74 * (v - y))
        )
        keep &= (uv[:, 0] >= x + 0.16 * (u - x)) & (uv[:, 0] < u - 0.16 * (u - x))
        pts = points[keep]
        # Group foreground and wall returns along planar range. Do not silently
        # choose the wall when two clusters have comparable support.
        if len(pts) < self.cfg["min_points"]:
            return None, "SPARSE"
        distances = np.linalg.norm(pts[:, :2], axis=1)
        order = np.argsort(distances)
        groups = np.split(order, np.flatnonzero(np.diff(distances[order]) > self.cfg["depth_gap_m"]) + 1)
        groups = sorted(groups, key=len, reverse=True)
        g = groups[0]
        if len(g) < self.cfg["min_points"] or len(g) < 0.65 * len(pts):
            return None, "MIXED_DEPTH"
        ranges = distances[g]
        if np.quantile(ranges, 0.9) - np.quantile(ranges, 0.1) > 0.55:
            return None, "WIDE_DEPTH"
        xy = np.median(pts[g, :2], axis=0)
        if self.last is not None:
            ts, prev = self.last
            dt = stamp - ts
            if dt <= 0:
                return None, "TIME_ORDER"
            if (
                dt < 1.0
                and np.linalg.norm(xy - prev) > self.cfg["max_jump_m"] + dt * self.cfg["max_relative_speed"]
            ):
                return None, "RANGE_JUMP"
        self.last = stamp, xy
        return Estimate(float(xy[0]), float(xy[1]), int(len(g))), "OK"

    def corridor(self, base):
        if not len(base):
            return "NO_CLEARANCE_DATA"
        x, y, z = base.T
        c = self.cfg
        x0, x1 = c["corridor_x_m"]
        z0, z1 = c["corridor_z_m"]
        g0, g1 = c["ground_z_m"]
        band = (x >= x0) & (x <= x1) & (np.abs(y) < c["corridor_half_width_m"])
        if np.count_nonzero(band & (z >= z0) & (z <= z1)) >= c["min_clearance_points"]:
            return "OBSTACLE"
        ground = band & (z >= g0) & (z <= g1)
        if np.count_nonzero(ground) < c["min_ground_points"] or not (
            np.any(ground & (y < 0)) and np.any(ground & (y >= 0))
        ):
            return "NO_CLEARANCE_DATA"
        return "OK"
