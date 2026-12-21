"""Offline equivalence check for the 20 mm-voxel linkage in strict32.components32.

Reference = exact 40 mm query_pairs on raw mm points.
The voxel index must preserve every 40 mm component, with no splits or merges.
"""
import sys
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import strict32


def ref_components(points):
    if not len(points):
        return []
    xyz = points[:, :3].astype(np.float64)
    _, take = np.unique(xyz, axis=0, return_index=True)
    pts = points[take]
    tree = cKDTree(pts[:, :3])
    pairs = tree.query_pairs(40, output_type="ndarray")
    graph = csr_matrix(
        (np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])),
        shape=(len(pts), len(pts)),
    )
    _, label = connected_components(graph, directed=False)
    return [pts[label == k] for k in range(int(label.max()) + 1)]


def key_row(row):
    return tuple(row[:3])


def check(name, points):
    old = ref_components(points)
    new = list(strict32.components32(points))
    old_map = {}
    for cid, comp in enumerate(old):
        for r in comp:
            old_map[key_row(r)] = cid
    new_map = {}
    for cid, comp in enumerate(new):
        for r in comp:
            new_map[key_row(r)] = cid
    assert set(old_map) == set(new_map), (name, "point set mismatch")
    splits = 0
    for comp in old:
        cid = {new_map[key_row(r)] for r in comp}
        if len(cid) != 1:
            splits += 1
    assert splits == 0, (name, f"{splits} split components")
    merges = sum(
        1
        for nid in set(new_map.values())
        if len({old_map[k] for k in old_map if new_map[k] == nid}) > 1
    )
    assert merges == 0, (name, f"{merges} merged components")
    print(
        f"  {name}: points={len(points)} old_comp={len(old)} new_comp={len(new)} "
        f"splits=0 merges={merges}"
    )
    return len(old), len(new), merges


def rng(seed):
    return np.random.default_rng(seed)


def dense_wall(seed=0):
    g = rng(seed)
    x = np.arange(0.0, 800.0, 5.0)
    y = np.arange(-250.0, 250.0, 5.0)
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack(
        (
            X.ravel(),
            Y.ravel(),
            200 + g.normal(0, 1.5, X.size),
            np.full(X.size, 180.0),
            np.ones(X.size),
        )
    )
    return pts


def chain(seed=0):
    g = rng(seed)
    t = np.arange(0, 2000, 30.0)
    pts = np.column_stack(
        (t, g.normal(0, 1, t.size), g.normal(0, 1, t.size), np.full(t.size, 150.0), np.ones(t.size))
    )
    return pts


def two_blobs(gap_mm, seed=0):
    g = rng(seed)
    a = g.normal(0, 12, (400, 3))
    b = g.normal(0, 12, (400, 3))
    b[:, 0] += gap_mm
    pts = np.column_stack((np.vstack([a, b]), np.full(800, 150.0), np.ones(800)))
    return pts


if __name__ == "__main__":
    print("strict32.components32 离线等价性验证")
    cases = [
        ("dense_wall_5mm", dense_wall()),
        ("sparse_chain_30mm", chain()),
        ("two_blobs_60mm_gap", two_blobs(60)),
        ("two_blobs_120mm_gap", two_blobs(120)),
        ("voxel_boundary", np.array([[x, 0, 50, 50, 1] for x in (0., 19., 59., 99.01, 100.)])),
        ("mixed_density", rng(42).uniform(-200, 200, (600, 5))),
    ]
    for name, pts in cases:
        check(name, pts)
    # Dense clutter timing, shaped like the observed 9k-point near cluster.
    pts = dense_wall(1)[:9500]
    t0 = time.perf_counter()
    old = ref_components(pts)
    t_old = time.perf_counter() - t0
    t0 = time.perf_counter()
    new = list(strict32.components32(pts))
    t_new = time.perf_counter() - t0
    assert len(old) >= 1 and len(new) >= 1
    print(
        f"  dense_9500 timing: exact={t_old*1000:.1f} ms decimated={t_new*1000:.1f} ms "
        f"speedup={t_old/t_new:.1f}x"
    )
    print("OK")
