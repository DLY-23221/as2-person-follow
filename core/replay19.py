"""Offline R6.18 -> R6.22 replay on stored post-deskew candidates only."""

import argparse, copy, csv, json, sys, zipfile
from pathlib import Path
from collections import Counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from path6 import N, MID, occupancy
from evidence19 import Confirmation
from follow17 import Follow, Map, RecordedBank, refine
from person6 import settings
from drive6 import verified


def grid(row, key):
    m = np.zeros((N, N), bool)
    cells = np.array(row["map17"][key], int).reshape(-1, 2)
    if (np.abs(cells) > 24).any():
        raise ValueError("map extent")
    m[tuple((cells + MID).T)] = True
    return m


def replay(report, detail=None):
    with zipfile.ZipFile(report) as z:
        if (
            z.getinfo("trace.jsonl").file_size > 512 * 1024**2
            or z.getinfo("summary.json").file_size > 1024**2
        ):
            raise ValueError("oversized report")
        meta = json.loads(z.read("summary.json"))
        if meta["version"] != "R6.18" or not meta["preview"]:
            raise ValueError("需要 R6.18 预演报告")
        rows = [json.loads(l) for l in z.read("trace.jsonl").splitlines()]
    bank = RecordedBank()
    confirmation = Confirmation()
    baseline = Follow(settings(), meta["distance_goal_m"])
    new = Follow(settings(), meta["distance_goal_m"])
    modes = Counter()
    stats = Counter()
    records = []
    last_old = last_new = False
    max_count = 0
    for r in rows:
        if "map17" not in r:
            baseline.reset()
            new.reset()
            confirmation.reset()
            continue
        th = r["path"]
        env = Map(grid(r, "floor"), grid(r, "occ"), th["twist"], th, grid(r, "weak"), grid(r, "drops"))
        old = baseline.step(copy.deepcopy(r), env)
        if r["follow6"]["why"] == "PROCESS_STALE":
            baseline.reset()
            new.reset()
            confirmation.reset()
            stats["excluded_stale"] += 1
            continue
        if old["why"] != r["follow6"]["why"]:
            stats["baseline_mismatch"] += 1
        raw = np.asarray(th["near18"], int).reshape(-1, 11)
        b = np.zeros((N, N), "f")
        pos = raw[(raw[:, 10] & 1) > 0]
        if not th["near18_truncated"]:
            np.add.at(b, (MID + pos[:, 8], MID + pos[:, 9]), 1)
            rgb = np.zeros_like(b, bool)
            rgb[tuple((pos[(pos[:, 10] & 4) > 0, 8:10] + MID).T)] = True
            zone = np.s_[MID + 7 : MID + 20, MID - 5 : MID + 6]
            stats["grid_mismatch"] += int(((occupancy(b) | env.down | rgb)[zone] != env.occupied[zone]).any())
        else:
            stats["truncated"] += 1
        th["scan_ns"] = int(r["stamp_ns"])
        refine(env, r["t_s"], confirmation, bank, r["seq"])
        p = new.step(copy.deepcopy(r), env)
        if p["valid"] and not verified(dict(p, t=r["t_s"])):
            raise ValueError("guard mismatch")
        if r["state"] != "TRACK":
            continue
        stats["track"] += 1
        a = old["why"] == "TRAJECTORY_BLOCKED"
        b = p["why"] == "TRAJECTORY_BLOCKED"
        stats["old_blocks"] += int(a)
        stats["new_blocks"] += int(b)
        stats["old_runs"] += int(a and not last_old)
        stats["new_runs"] += int(b and not last_new)
        last_old, last_new = a, b
        modes[p["why"]] += 1
        q = th["evidence19"]
        n = max((v["count"] for v in q["clusters"] if not v["protect"]), default=0)
        max_count = max(n, max_count)
        stats["pending_frames"] += int(bool(q["pending"]))
        stats["confirmed_frames"] += int(bool(q["confirmed"]))
        stats["immediate_frames"] += int(bool(q["immediate"]))
        records.append(
            [
                r["seq"],
                r["t_s"],
                old["why"],
                p["why"],
                n,
                len(q["immediate"]),
                len(q["confirmed"]),
                len(q["changed"]),
            ]
        )
    if detail:
        with Path(detail).open("x", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "帧号",
                    "时间_秒",
                    "R6.18计划",
                    "R6.22计划",
                    "普通点群最大连续帧数",
                    "独立保护格数",
                    "确认格数",
                    "复核移除格数",
                ]
            )
            w.writerows(records)
    return dict(stats, rows=len(rows), max_streak=max_count, plans=dict(modes))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    print(json.dumps(replay(args.report, args.csv), indent=2, ensure_ascii=False))
