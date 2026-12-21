"""Named on-disk maps. Registration and persistence run outside the motion loop.

5 cm cells. Columns x,y,floor_votes,structure_votes,confirmed_votes.
Structure is a place-recognition cue only. All coordinates in the local start frame.
"""

from pathlib import Path
import os, math, re, zipfile
import cv2
import numpy as np
from scipy.spatial import cKDTree
from path6 import CELL, MID
from wire43 import save


def valid(name):
    return isinstance(name, str) and re.fullmatch(r"[\w-]{1,64}", name) is not None


def rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def transform(points, tf):
    return points @ rot(tf[2]).T + np.asarray(tf[:2])


def features(rows):
    return rows[(rows[:, 3] >= 3) & (rows[:, 3] > rows[:, 2]), :2]


def image_points(points):
    # Correlative scan matching at 10 cm resolution, refine at 5 cm.
    pts = np.rint(points / 2).astype(int)
    lo = pts.min(axis=0)
    shape = pts.max(axis=0) - lo + 1
    if shape.max() > 720:
        raise ValueError("map_extent")
    a = np.zeros(tuple(shape), np.float32)
    a[tuple((pts - lo).T)] = 1.0
    return a, lo


def locate(fixed, live):
    """No shared odom origin assumed. Reject ambiguous/low-structure matches."""
    if min(len(fixed), len(live)) < 36:
        return None
    if min(np.linalg.eigvalsh(np.cov(live.T))) < 9:
        return None
    dst, lo = image_points(fixed)
    pad = 60
    dst = np.pad(dst, pad)
    dst = cv2.GaussianBlur(dst, (5, 5), 0.85)
    options = []
    center = live.mean(axis=0)
    for deg in range(-180, 180, 5):
        a = math.radians(deg)
        q = (live - center) @ rot(a).T
        tmp, l = image_points(q)
        if max(tmp.shape) > 110:
            continue
        tmp = cv2.GaussianBlur(np.pad(tmp, 2), (5, 5), 0.85)
        scores = cv2.matchTemplate(dst, tmp, cv2.TM_CCORR_NORMED)
        for _ in range(2):
            _, value, _, (j, i) = cv2.minMaxLoc(scores)
            origin = (np.array([i, j]) + lo - pad - l + 2) * 2
            options.append((value, a, origin))
            scores[max(0, i - 5) : i + 6, max(0, j - 5) : j + 6] = 0
    if not options:
        return None
    tree = cKDTree(fixed)
    results = []
    for quality, yaw, origin in sorted(options, key=lambda p: -p[0])[:24]:
        if quality < 0.36:
            continue
        shift = origin - center @ rot(yaw).T
        for _ in range(8):
            x = live @ rot(yaw).T + shift
            dist, idx = tree.query(x)
            ok = dist <= 3.0
            if ok.sum() < 30:
                break
            a = live[ok].astype(float)
            b = fixed[idx[ok]].astype(float)
            u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
            if np.linalg.det(u @ vt) < 0:
                u[:, -1] *= -1
            mat = u @ vt
            yaw = math.atan2(mat[0, 1], mat[0, 0])
            shift = b.mean(0) - a.mean(0) @ mat
        dist, idx = tree.query(live @ rot(yaw).T + shift)
        ok = dist <= 1.7
        if ok.mean() < 0.70 or len(np.unique(idx[ok])) < 0.50 * len(live):
            continue
        score = float(np.exp(-0.5 * dist**2).mean())
        results.append((score, np.array([*shift, yaw])))
    results.sort(key=lambda p: -p[0])
    if not results or results[0][0] < 0.60:
        return None
    score, tf = results[0]
    if any(score - s < 0.08 and not similar(tf, f) for s, f in results[1:]):
        return None
    return tf


def similar(a, b):
    return np.linalg.norm(a[:2] - b[:2]) < 4 and abs(
        math.remainder(a[2] - b[2], 2 * math.pi)
    ) < math.radians(8)


def consolidate(rows):
    if not len(rows):
        return np.empty((0, 5), np.int32)
    packed = np.ascontiguousarray(rows[:, :2], dtype=np.int32).view(np.int64).ravel()
    keys, inv = np.unique(packed, return_inverse=True)
    xy = keys.view(np.int32).reshape(-1, 2)
    v = np.zeros((len(xy), 3), np.int32)
    np.add.at(v, inv.ravel(), rows[:, 2:])
    return np.column_stack((xy, np.minimum(v, 255))).astype(np.int32)


def merge(old, current, tf):
    change = current.copy()
    change[:, :2] = np.rint(transform(current[:, :2], tf))
    change = consolidate(change)
    # Keep older cells outside the new observations. Replace contradictory
    # evidence only after repeated direct observations in the current session.
    prev = old.copy()
    if len(prev) and len(change):
        d, j = cKDTree(change[:, :2]).query(prev[:, :2])
        near = change[j]
        clear = (d < 0.5) & (near[:, 2] >= 3) & (near[:, 3] == 0) & (near[:, 4] == 0)
        prev[clear, 3:] = 0
        prev[(d < 0.5) & (near[:, 3] >= 3) & (near[:, 2] == 0), 2] = 0
    return consolidate(np.vstack([prev, change]))


def unpack(path):
    with np.load(path, allow_pickle=False) as f:
        data = f["cells"]
        if (
            f["schema"].item() != 47
            or f["cell"].item() != CELL
            or data.dtype != np.int32
            or data.ndim != 2
            or data.shape[1] != 5
            or len(data) > 2000000
            or (abs(data[:, :2].astype(float)) > 100000).any()
            or (data[:, 2:] < 0).any()
            or (data[:, 2:] > 255).any()
        ):
            raise ValueError("invalid map")
        return data


def atomic(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, schema=47, cell=CELL, cells=rows)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def render(path, rows):
    if not len(rows):
        return
    xy = rows[:, :2]
    z = xy.max(0) - xy.min(0) + 1
    if z.max() > 1600:
        return
    canvas = np.full((int(z[0]) + 12, int(z[1]) + 12, 3), [36, 28, 19], np.uint8)
    pts = xy.max(0) - xy + 6
    for k, mask in [
        ((133, 123, 61), rows[:, 2] >= 2),
        ((187, 187, 187), rows[:, 3] >= 3),
        ((47, 156, 246), rows[:, 4] >= 1),
    ]:
        canvas[tuple(pts[mask].T)] = k
    img = cv2.resize(canvas, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), img)


class Place:
    def __init__(self, root, name, run):
        if not valid(name) or not valid(run):
            raise ValueError("invalid map name")
        self.folder = Path(root) / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.run = run
        self.base = self.folder / "current.npz"
        self.load_prior()
        self.sessions = []
        self.epoch = None
        self.prior = None
        self.status = "PRIOR_INVALID" if self.invalid else ("NEW" if self.old is None else "LOCATING")
        self.count = 0

    def load_prior(self):
        self.invalid = False
        try:
            self.old = unpack(self.base) if self.base.exists() else None
        except (ValueError, KeyError, EOFError, zipfile.BadZipFile, OSError):
            self.old = None
            self.invalid = True

    def add(self, g):
        meta = g.diag.get("map47")
        if not meta:
            return
        epoch = meta["epoch"]
        if epoch != self.epoch:
            if self.epoch is not None:
                self.finish()
                self.load_prior()
            self.epoch = epoch
            self.origin = np.asarray(g.diag["odom30"], float)
            self.prior = None
            self.match = None
            self.tf = None
            self.pending = []
            self.table = np.empty((0, 5), np.int32)
            self.count = 0
            self.status = (
                "PRIOR_INVALID" if self.invalid else ("NEW" if self.old is None else "LOCATING")
            )
        x, y, a = g.diag["odom30"]
        shift = (np.array([x, y]) - self.origin[:2]) @ rot(self.origin[2]) / CELL
        M = rot(a - self.origin[2])
        # Keep only projected geometry. No camera, text, person tracks or embeddings.
        layers = [
            np.argwhere(g.floor & ~g.down & ~g.occupied) - MID,
            getattr(g, "place_features", np.empty((0, 2))),
            np.argwhere(g.occupied) - MID,
        ]
        for idx, pts in enumerate(layers):
            if not len(pts):
                continue
            xy = (
                np.unique(
                    np.ascontiguousarray(np.rint(pts @ M.T + shift), dtype=np.int32).view(np.int64)
                )
                .view(np.int32)
                .reshape(-1, 2)
            )
            arr = np.zeros((len(xy), 5), np.int32)
            arr[:, :2] = xy
            arr[:, idx + 2] = 1
            self.pending.append(arr)
        self.count += 1
        if self.count % 15 == 0:
            self.flush()
            if self.old is not None and self.tf is None:
                live = features(self.table)
                near = live[(np.abs(live - shift) < 48).all(axis=1)]
                try:
                    tf = locate(features(self.old), near)
                except ValueError:
                    tf = None
                if tf is not None and self.match is not None and similar(tf, self.match):
                    self.tf = tf
                    self.status = "ALIGNED"
                    self.prior = (self.origin.copy(), tf.copy(), cKDTree(features(self.old)), epoch)
                self.match = tf
        if self.count % 60 == 0:
            atomic(self.folder / f"{self.run}_{epoch}_partial.npz", self.table)

    def flush(self):
        if self.pending:
            self.table = consolidate(np.vstack([self.table, *self.pending]))
            self.pending.clear()

    def overlay(self, g):
        ref = self.prior
        if not ref or not g or (g.diag.get("map47") or {}).get("epoch") != ref[3]:
            return []
        origin, tf, tree, _ = ref
        x, y, a = g.diag["odom30"]
        shift = (np.array([x, y]) - origin[:2]) @ rot(origin[2]) / CELL
        pts = tree.data[tree.query_ball_point(transform(shift, tf), 35.0)]
        p = ((pts - tf[:2]) @ rot(tf[2]) - shift) @ rot(a - origin[2])
        return np.rint(p[(np.abs(p) <= 24).all(axis=1)]).astype(int).tolist()

    def finish(self):
        if self.epoch is None:
            return
        self.flush()
        stem = f"{self.run}_{self.epoch}"
        file = self.folder / (stem + ".npz")
        table = self.table
        status = self.status
        if self.old is None and len(table) and not self.invalid:
            status = "CREATED"
        elif self.tf is not None:
            table = merge(self.old, self.table, self.tf)
            status = "UPDATED"
        else:
            status = "SEPARATE"
        atomic(file, table)
        if status != "SEPARATE":
            atomic(self.base, table)
            render(self.base.with_suffix(".png"), table)
        render(file.with_suffix(".png"), table)
        (self.folder / (stem + "_partial.npz")).unlink(missing_ok=True)
        note = dict(
            status=status,
            version=file.name,
            samples=self.count,
            cells=len(table),
            transform_xy_cells_yaw_rad=self.tf.tolist() if self.tf is not None else None,
        )
        save(file.with_suffix(".json"), note)
        self.sessions.append(note)
        self.epoch = None
        self.prior = None
        self.status = status
