import sys, json, math
from pathlib import Path
import numpy as np

version_dir = Path(sys.argv[1])
root = version_dir.parent
sys.path[:0] = [str(version_dir), str(root / "core"), str(root)]

from grid50 import Scene, N, M, D, rot, PASSAGE
from lattice50 import guidance, search, cspace, dense, sweep, corridor56

def cell(x, y):
    return (int(round(x / D)) + M, int(round(y / D)) + M)

def build_scene(walls, yaw=0.0):
    occ = np.zeros((N, N), bool)
    for (x, y) in walls:
        i, j = cell(x, y)
        if 0 <= i < N and 0 <= j < N:
            occ[i, j] = True
    return Scene(occ, np.ones((N, N), bool), yaw=yaw, rear=True)

def wall_rect(x0, x1, y0, y1, step=0.05):
    pts = []
    x = x0
    while x <= x1 + 1e-6:
        y = y0
        while y <= y1 + 1e-6:
            pts.append((x, y)); y += step
        x += step
    return pts

def run(person, v, gap, walls, yaw=0.0):
    s = build_scene(walls, yaw)
    goal, cost = guidance(s, np.array(person, float), np.array(v, float), np.empty((0, 2)), gap)
    mask = cspace(s)
    path, reason, expanded = search(s, np.array(person, float), goal, gap, cost, mask)
    sweep_ok = sweep(s, dense(path)) if len(path) else "NO_PATH"
    width = corridor56(s, dense(path)) if len(path) else 0.0
    wall = np.array([[x, y] for (x, y) in walls], float)
    margin = float(np.min(np.linalg.norm(path[:, None, :2] - wall[None, :, :], axis=2))) if len(path) and len(wall) else float('inf')
    return dict(
        goal=goal.round(4).tolist(),
        search_reason=reason,
        path_len=int(len(path)),
        final_sweep=sweep_ok,
        corridor_width_m=round(width, 4),
        passage_ok=bool(len(path) and width >= PASSAGE),
        min_wall_clearance_m=round(margin, 4),
        path_xy=[[round(float(x),3), round(float(y),3)] for x, y, _ in path],
    )

gap = 0.5
scenes = {
    "wall_side_turn_right": dict(person=[1.5, 0.15], v=[0.0, 1.5], walls=wall_rect(0.60, 1.00, 0.20, 1.50)),
}
out = {k: run(sc["person"], sc["v"], gap, sc["walls"]) for k, sc in scenes.items()}
print(json.dumps(out, ensure_ascii=False, indent=2))
