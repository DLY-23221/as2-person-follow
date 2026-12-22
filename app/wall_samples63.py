"""Local sensor capture and offline replay of the exact Strict32 input."""
import argparse
import json
import sys
from pathlib import Path
from queue import Full, Queue
from threading import Thread

import numpy as np


def sample(world, seq, t):
    d = world.diag
    item = dict(points=world.wall_input63, seq=seq, t=t, ns=d["scan_ns"],
                twist=world.twist, plane=d["plane"],
                corners=d["evidence19"]["geometry42"]["corners"])
    if hasattr(world, "raw_cdr64"):
        # Exact PointCloud2 packet, including returns outside the local ROI.
        # source indexes the original flattened packet, before finite/self masks.
        item.update(cdr=world.raw_cdr64, **world.scan64)
        item.update(floor=world.floor, occupied=world.occupied, down=world.down)
        if d.get("registered") and "odom30" in d:
            item["pose"] = d["odom30"]
        if hasattr(world, "edge_points64"):
            item["edge_points"] = world.edge_points64
    return item


def channels(data):
    if "laser_xyz" not in data:
        return None
    return {key:data[key] for key in ("laser_xyz","source","ring","timestamp",
                                       "intensity","protected","origin") if key in data}


class SessionSamples:
    """Bounded, write-only recording. The control loop never waits for storage."""

    def __init__(self, out):
        self.folder = out.parent / "local" / "wall_samples"
        self.folder.mkdir(parents=True, exist_ok=False)
        self.saved = self.failed = self.skipped = 0
        self.queue = Queue(maxsize=8)
        self.thread = None

    def add(self, world, seq, t):
        if world is None:
            return
        if self.thread is None:
            self.thread = Thread(target=self._writer, name="point-log", daemon=True)
            self.thread.start()
        try:
            item = sample(world, seq, t)
            # Sensor arrays are newly allocated for this frame. The CDR
            # view normally points into immutable bytes held by the queue.
            for name in ("points", "twist", "plane", "floor", "occupied", "down"):
                if name not in item:
                    continue
                item[name] = np.array(item[name], copy=True)
            self.queue.put_nowait(item)
        except Full:
            self.skipped += 1
        except (AttributeError, KeyError, ValueError):
            self.failed += 1

    def _writer(self):
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                dest = self.folder / f"{item['seq']:08d}.npz"
                with dest.with_suffix(".part").open("xb") as handle:
                    np.savez(handle, **item)
                dest.with_suffix(".part").replace(dest)
                self.saved += 1
            except Exception:
                self.failed += 1
            finally:
                self.queue.task_done()

    def flush(self):
        self.queue.join()

    def close(self):
        if self.thread is not None:
            self.queue.put(None)
            self.thread.join()
            self.thread = None


class WallSamples:
    def __init__(self, out, *, live):
        if live:
            raise ValueError("PREVIEW_ONLY")
        self.folder = out.parent / "local" / "wall_samples"
        self.folder.mkdir(parents=True, exist_ok=False)
        self.saved = self.failed = 0

    def add(self, world, seq, t):
        if world is None or self.saved + self.failed >= 150:
            return
        dest = self.folder / f"{seq:08d}.npz"
        try:
            with dest.open("xb") as handle:
                np.savez(handle, **sample(world, seq, t))
        except OSError:
            self.failed += 1
        else:
            self.saved += 1


def replay(folder, *, corner_review=False):
    from strict32 import Strict32

    sensor = Strict32(corner_review=corner_review)
    stats = dict(corner_review=corner_review, paired_points=0, outside_points=0,
                 ring_frames=0, detached_points=0, frames=0, original_corner_frames=0, corner_frames=0,
                 spatial_refit_frames=0, two_confirmed_walls=0,
                 layer_corner_frames=0, confirmed_corner_frames=0)
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            _, _, audit = sensor.scan(data["points"], int(data["seq"]), float(data["t"]),
                                      int(data["ns"]), data["twist"], data["plane"], rays=channels(data),
                                      pose=data.get("pose"))
            stats["original_corner_frames"] += int(data["corners"] > 0)
        stats["frames"] += 1
        geo = audit["geometry42"]
        edge = audit.get("range64", {})
        stats["ring_frames"] += int(edge.get("source")=="ring")
        stats["detached_points"] += edge.get("edge_points",0)
        review = geo.get("review63", {})
        stats["paired_points"] += review.get("paired", 0)
        stats["outside_points"] += review.get("outside", 0)
        stats["corner_frames"] += int(geo["corners"] > 0)
        stats["layer_corner_frames"] += int(geo.get("layer_corners63", 0) > 0)
        stats["confirmed_corner_frames"] += int(geo["confirmed_corners63"] > 0)
        stats["spatial_refit_frames"] += int(any(m.get("spatial_refit63") for m in geo["planes"]))
        stats["two_confirmed_walls"] += int(sum(c["kind42"] == "WALL" and c["decision"] == "CONFIRMED"
                                                  for c in audit["clusters"]) >= 2)
    if not stats["frames"]:
        raise ValueError("没有找到墙面点云样本")
    return stats


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(project / "core"), str(project)]
    parser = argparse.ArgumentParser(description="离线重算预演中的墙面拟合与连续帧确认")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--corner-review", action="store_true", help="试验端点与扫描线复核")
    args = parser.parse_args()
    print(json.dumps(replay(args.folder, corner_review=args.corner_review), indent=2))
