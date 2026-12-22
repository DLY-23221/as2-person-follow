"""Offline A/B replay from a local session. No device or motion interface."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

project = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(project / "core"), str(project)]
from echoes63 import JointStrict63
from fast59 import grid_record
from follow17 import Map, cells
from follow56 import Follow
from path6 import MID, N
from person6 import settings
from recovery57 import Search
from strict32 import Strict32
from wall_samples63 import channels


def mask(points):
    grid = np.zeros((N,N), bool)
    if points:
        idx = np.asarray(points, dtype=int) + MID
        if idx.ndim != 2 or idx.shape[1] != 2 or idx.min() < 0 or idx.max() >= N:
            raise ValueError("grid bounds")
        grid[tuple(idx.T)] = True
    return grid


class Arm:
    def __init__(self, config, review):
        legs = config["leg_filter"]
        self.scanner = (JointStrict63 if legs else Strict32)(
            filter_body=legs, corner_review=review)
        cfg = settings()
        self.follow = Follow(cfg, config["distance_goal_m"],
                             max_forward=config["max_forward_command_mps"])
        self.search = Search(cfg, config["search_step"]) if config["auto_search"] else None
        self.reasons = Counter()
        self.times = []
        self.totals = Counter()

    def step(self, line, data):
        row = json.loads(line)
        diag = row["path"]
        if int(data["ns"]) != diag["scan_ns"] or int(data["seq"]) != row["seq"]:
            raise ValueError("sample and trace do not match")
        row.pop("rear58", None)
        world = Map(mask(row["map17"]["floor50"]), mask([]), diag["twist"], diag,
                    mask([]), mask([]))
        world.scan64 = channels(data)
        start = time.perf_counter()
        self.scanner.observe(world, data["points"], row["seq"], float(data["t"]), int(data["ns"]))
        self.times.append(1000*(time.perf_counter()-start))
        row["map17"] = grid_record(world, cells)
        audit = diag["evidence19"]
        geo = audit["geometry42"]
        edge = audit.get("range64",{})
        self.totals["rings"] += int(edge.get("source")=="ring")
        self.totals["ray_clears"] += len(edge.get("ray_free64",()))
        self.totals["corner"] += int(geo["corners"] > 0)
        self.totals["confirmed_corner"] += int(geo["confirmed_corners63"] > 0)
        self.totals["near"] += int(any(5 <= x <= 10 and abs(y) <= 4 for x,y in audit["confirmed"]))
        packet = self.follow.step(row, world, search=self.search)
        if self.search:
            self.search.remember(row, packet)
        self.reasons[packet["why"]] += 1
        return packet["why"]

    def summary(self):
        return dict(self.totals, plans=dict(self.reasons),
                    scan_ms_p50_p95=np.percentile(self.times,[50,95]).round(2).tolist())


def compare(folder):
    report = folder / "report"
    config = json.loads((report/"summary.json").read_text())
    arms = [Arm(config, review) for review in (False, True)]
    samples = folder / "local" / "wall_samples"
    frames = selected = missing = changes = 0
    with (report/"trace.jsonl").open() as trace:
        for line in trace:
            row = json.loads(line)
            if "map17" not in row or not row["path"].get("strict32"):
                continue
            path = samples / f"{row['seq']:08d}.npz"
            if not path.is_file():
                missing += 1
                continue
            with np.load(path, allow_pickle=False) as saved:
                data = {key:saved[key] for key in saved.files if key!="cdr"}
            left,right = [arm.step(line,data) for arm in arms]
            changes += int(left != right)
            frames += 1
            selected += int(row.get("target_id") is not None)
    if not frames:
        raise ValueError("未找到与实验日志匹配的本地点云")
    return dict(run=folder.name, frames=frames, selected=selected,
                missing=missing, different_plan_reasons=changes,
                default=arms[0].summary(), review=arms[1].summary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="同帧重算两套感知和跟随规划，不发送运动指令")
    parser.add_argument("runs", nargs="+", type=Path)
    for folder in parser.parse_args().runs:
        print(json.dumps(compare(folder), ensure_ascii=False), flush=True)
