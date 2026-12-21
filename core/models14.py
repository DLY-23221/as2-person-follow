"""Diagnostic AS2 URDF geometry. Always work on original, pre-deskew points."""

import csv, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from path6 import TL32, indices, floor_plane
from study65 import box
from terrain612 import slope

MODEL = json.loads(Path(__file__).with_name("as2_geometry.json").read_text())
JOINTS = [j for j in MODEL["joints"] if j["limit"] is not None]
NAMES = [j["name"] for j in JOINTS]


def pose(data):
    return np.asarray(data[0]), Rotation.from_euler("xyz", data[1]).as_matrix()


def sdf(points, shape):
    """Signed distance to one URDF primitive in its parent link frame, in m."""
    t, R = pose(shape["pose"])
    local = (points - t) @ R
    dims = shape["size"]
    if shape["kind"] == "sphere":
        return np.linalg.norm(local, axis=1) - dims[0]
    if shape["kind"] == "box":
        q = abs(local) - np.asarray(dims) * 0.5
    elif shape["kind"] == "cylinder":
        q = np.column_stack(
            [np.linalg.norm(local[:, :2], axis=1) - dims[0], abs(local[:, 2]) - 0.5 * dims[1]]
        )
    else:
        raise ValueError("未知 URDF 几何")
    return np.linalg.norm(q.clip(min=0), axis=1) + np.minimum(q.max(axis=1), 0.0)


def fixed(p):
    return np.minimum.reduce([sdf(p, shape) for shape in MODEL["collisions"]["base_link"]])


def geometry_report():
    c = MODEL["collisions"]["base_link"]
    ball = next(x for x in c if x["kind"] == "sphere")
    return dict(
        model=MODEL["model"],
        source=MODEL["source"],
        blob=MODEL["blob"],
        base_primitives=len(c),
        ball_max_x_m=sum((ball["pose"][0][0], ball["size"][0])),
        project_lidar_origin_m=TL32.tolist(),
        lidar_in_sphere=bool(sdf(TL32[None], ball)[0] < 0),
        shadow_enabled=False,
        extrinsics_verified=False,
        collision_missing=[n for n, v in MODEL["collisions"].items() if not v],
    )


class JointSeries:
    """Optional named, already clock-aligned joint positions. No guessed motor order."""

    def __init__(self, path):
        with Path(path).open(encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            if not reader.fieldnames or sorted(reader.fieldnames) != sorted(["t"] + NAMES):
                raise ValueError("关节表须含 t 和 12 个 URDF 关节名")
            a = np.array([[float(r[k]) for k in ["t"] + NAMES] for r in reader])
        if len(a) < 2 or not np.isfinite(a).all() or (np.diff(a[:, 0]) <= 0).any():
            raise ValueError("关节时钟或数据无效")
        self.t = a[:, 0]
        self.q = a[:, 1:]
        limits = np.asarray([j["limit"] for j in JOINTS])
        if (self.q < limits[:, 0]).any() or (self.q > limits[:, 1]).any():
            raise ValueError("关节角超出 AS2 URDF 范围，检查单位、名称与零位")

    def sample(self, t):
        i = np.searchsorted(self.t, t, side="right").clip(1, len(self.t) - 1)
        if t.min() < self.t[0] or t.max() > self.t[-1] or np.any(self.t[i] - self.t[i - 1] > 0.035):
            raise ValueError("关节角未覆盖扫描时刻或采样间隔超过 35 ms")
        return {name: np.interp(t, self.t, q) for name, q in zip(NAMES, self.q.T)}


def link_poses(q):
    """Forward kinematics in the AS2 base frame for every requested time."""
    k = len(q[NAMES[0]])
    out = {"base_link": (np.zeros((k, 3)), np.tile(np.eye(3), (k, 1, 1)))}
    for j in MODEL["joints"]:
        t0, R0 = out[j["parent"]]
        offset, rot = pose(j["pose"])
        t = t0 + R0 @ offset
        R = R0 @ rot
        if j["limit"] is not None:
            R = R @ Rotation.from_rotvec(q[j["name"]][:, None] * j["axis"]).as_matrix()
        out[j["child"]] = (t, R)
    return out


def moving_parts(points, dt, end, series):
    # Quantise within 0.5 ms. Only query near-body returns with a physically
    # plausible reach for AS2. Missing angles invalidate the comparison.
    idx, back = np.unique(np.rint(dt * 1000).astype(int), return_inverse=True)
    transforms = link_poses(series.sample(end + idx * 0.001))
    use = np.flatnonzero((abs(points) < [0.76, 0.70, 0.63]).all(1))
    select = np.zeros(len(dt), bool)
    for name, (t, R) in transforms.items():
        if name == "base_link" or not MODEL["collisions"][name]:
            continue
        ids = back[use]
        local = np.einsum("ni,nij->nj", points[use] - t[ids], R[ids])
        for shape in MODEL["collisions"][name]:
            select[use] |= sdf(local, shape) <= 0
    return select


def gravity_plane(p, angles, anchor, plane, ground):
    """Level the scene with IMU and refit away from the head. No new ground cells."""
    prior = anchor[1][:2] + slope(angles) - slope(anchor[0])
    up = np.r_[-prior, 1.0]
    up /= np.linalg.norm(up)
    axis = np.cross(up, [0, 0, 1.0])
    mat = Rotation.from_rotvec(
        axis * (np.arctan2(np.linalg.norm(axis), up[2]) / max(1e-9, np.linalg.norm(axis)))
    ).as_matrix()
    level = p @ mat.T
    outer = (level[:, 0] > 0.56) | (abs(level[:, 1]) > 0.40)
    fit = floor_plane(*level[outer].T)
    empty = np.zeros(len(p), bool)
    if fit is None:
        return empty, dict(status="NO_FIT")
    (a, b, c), num = fit
    normal = np.array([-a, -b, 1.0]) @ mat
    mm = abs(c / normal[2] - plane[2]) * 1000
    # Reject implausible planes. Test only a narrow positive band with
    # existing ground on both sides. Never use a fitted plane to erase drops.
    if num < 60 or np.hypot(a, b) > 0.052 or mm > 35 or normal[2] < 0.95:
        return empty, dict(status="DISAGREE", inliers=int(num))
    dist = (p @ normal - c) / np.linalg.norm(normal)
    x, y, z = p.T
    local = (x > 0.36) & (x < 1.30) & (abs(y) < 0.62)
    ix = np.flatnonzero(local & (abs(dist) <= 0.05))
    ii, jj = indices(x[ix], y[ix])
    support = (box(ground)[ii, jj] >= 5) & (
        (ground[ii - 1, jj] & ground[ii + 1, jj]) | (ground[ii, jj - 1] & ground[ii, jj + 1])
    )
    empty[ix[support]] = True
    diag = dict(
        status="OK",
        inliers=int(num),
        normal=normal.tolist(),
        offset=float(c),
        center_diff_mm=round(float(mm), 3),
    )
    return empty, diag
