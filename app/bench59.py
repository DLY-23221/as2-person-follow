"""Replay only grid assembly + conversion to planner input, on one CPU process."""

import sys, json, zipfile
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base.parent / "core"), str(base.parent)]
from types import SimpleNamespace
from follow17 import cells
from path6 import N, MID
from fast59 import grid_record, Timing
from contextlib import nullcontext
from time import perf_counter_ns
import gc

z = zipfile.ZipFile(sys.argv[1])


def mask(arr):
    a = np.zeros((N, N), bool)
    if arr:
        a[tuple((np.array(arr) + MID).T)] = True
    return a


grids = []
for line in z.open("trace.jsonl"):
    x = json.loads(line)
    if "map17" in x and "floor50" in x["map17"]:
        t = x["map17"]
        g = SimpleNamespace(
            floor=mask(t["floor50"]),
            weak=mask(t["weak"]),
            down=mask(t["drops"]),
            occupied=mask(t["occ"]),
        )
        grids.append(g)


def old(g):
    return dict(
        floor=cells(g.floor),
        occ=cells(g.occupied),
        weak=cells(g.weak),
        drops=cells(g.down),
        floor50=(np.argwhere(g.floor) - np.array(g.floor.shape) // 2).tolist(),
    )


for g in grids:
    a = old(g)
    b = grid_record(g, cells)
    assert all(
        a[k] == (q.tolist() if isinstance(q, np.ndarray) else q) for k, q in b.items()
    )
if not grids:
    raise ValueError("no saved grids")
print(len(grids), "equal grid records")
for kind in ("old", "new", "new", "old"):
    gc.collect()
    timing = Timing()
    obs = []
    if kind == "old":
        gc.callbacks.append(timing.sample)
    with timing.run() if kind == "new" else nullcontext():
        for g in grids:
            t = perf_counter_ns()
            grid = old(g) if kind == "old" else grid_record(g, cells)
            f = np.array(grid["floor50"], float).reshape(-1, 2)
            obs.append((perf_counter_ns() - t) / 1e6)
            if kind == "new":
                saved = [grid[k].tolist() for k in ("floor", "floor50")]
    if kind == "old":
        gc.callbacks.remove(timing.sample)
    print(
        kind,
        "grid+planner_input_ms p50 p95 p99 max",
        np.percentile(obs, [50, 95, 99, 100]).round(3).tolist(),
        "gc_full_cycles",
        timing.full,
    )
