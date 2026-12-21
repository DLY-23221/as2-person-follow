"""Read-only paired comparison. No sensor I/O, SDK or publication.

The R6.7 baseline owns the raw point decisions and map. A separate planning
grid represents a hypothesis about transient returns on an existing template.
Only current measurements and bounded previous frames are used.
"""

from collections import Counter, deque
from math import hypot

import numpy as np

from audit63 import decode, dense
from path6 import Floor, MID, RADIUS, field, nearest, occupancy
from person6 import Planner
from preview66 import rules
import hashlib
import json
from pathlib import Path

from study65 import CAP, LIMIT, SHAPE, box

ROI = np.s_[MID : MID + 22, MID - 4 : MID + 12]
BLOCK = {"BODY_BLOCKED", "PATH_BLOCKED", "FLOOR_UNKNOWN", "NO_FLOOR", "NO_SCAN"}


def load_profile():
    raw = Path(__file__).with_name("empty68.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "456eb439b5a7b414fb343ac9d9940fb9df7ad8fa45bc90daab89fa285e1d66d1":
        raise ValueError("空地参考校验失败")
    ref = json.loads(raw)
    mean = np.zeros(SHAPE)
    cap = np.zeros(SHAPE)
    ext = np.zeros(SHAPE)
    for x, y, k, avg, std, maximum, outside in ref["cells"]:
        pos = x, y + 4, k
        mean[pos] = avg
        # Observed envelope with at most one extra count for sparse ground bins.
        pad = min(1 if x >= 13 else 4, int(np.ceil(std)))
        cap[pos] = maximum + pad if avg >= 1 else maximum
        ext[pos] = outside + pad if outside >= 3 else outside
    return np.array(ref["plane"]), mean, cap, ext, ref["side"]


PLANE, MEAN, CEIL, EXTERIOR, SIDE = load_profile()
REF_TOTAL = MEAN.sum(2)
HEAD = np.zeros(SHAPE[:2], bool)
HEAD[7:10, 3:6] = True
LOW = np.zeros_like(HEAD)
LOW[13:21, :9] = True
# Repeated calibrated low bins within 1 m. Keep unseen heights in the grid.
for level in (2, 3):
    bank = CAP[:, :, level]
    common = LOW & (bank > 0)
    bound = bank + np.minimum(2, np.ceil(np.sqrt(bank)))
    CEIL[:, :, level][common] = np.maximum(CEIL[:, :, level][common], bound[common])
    EXTERIOR[:, :, level][common] = np.maximum(EXTERIOR[:, :, level][common], bound[common])


def restore_floor(path, estimate=False):
    """Use exact logged counts, after the RGB retention and drop exclusions."""
    audit = path["near_audit"]
    if estimate and "strict68" not in audit:
        # R6.7 did not retain peak coordinates. A separate conservative pass
        # retains every density veto. Only the labelled estimate assumes a match.
        audit = dict(audit, strict68=[[], []])
    parts = decode(audit)
    grid, occ, allow, _, meta = rules(parts, audit, audit["detail66"])
    floor = Floor(None)
    floor.valid = True
    floor.info = {key: path[key] for key in ("near_audit", "echo", "rgb", "status")}
    floor.info["near_audit"] = audit
    floor.g = field(parts[5])
    floor.d = field(occ)
    floor.prefer_direct = meta["prefer_direct"]
    floor.packet68 = (parts, grid, occ, allow)
    if bool(floor.d[MID, MID] < RADIUS + 0.04) != path["echo"]["after_blocked"]:
        raise ValueError("R6.7 原始近场复算不一致")
    return floor


def weak_bins(parts, grid, allow, audit, path):
    """Model only previously observed returns, never erase an entire footprint."""
    plane, h, u, support, before, floor = parts
    echo = path["echo"]
    score = echo.get("scores", {})
    rgb = path.get("rgb", {})
    if (
        echo.get("reference") != "C"
        or score.get("anchor", 0) < 0.94
        or score.get("front", 0) < 0.93
        or abs(plane[2] - PLANE[2]) > 0.012
        or np.linalg.norm(plane[:2] - PLANE[:2]) > 0.02
        or rgb.get("state") not in ("NO_MASK_OVERLAP", "NO_CANDIDATES")
        or rgb.get("kept_by_rgb", 1)
        or rgb.get("overlap", 1)
    ):
        return None
    veto = dense(audit["veto65"], SHAPE[:2]).astype(bool)
    unknown = dense(audit["strict68"], SHAPE[:2]).astype(bool) if "strict68" in audit else veto
    col = h.sum(2)
    # The column topology has to match the reference in 3-D. Counts outside
    # the original body rectangle have their own bound. A dense *new* return
    # vetoes subtraction even if the 5 cm profile still looks familiar.
    familiar = (h <= CEIL).all(2) & (u <= EXTERIOR).all(2) & ~unknown
    similarity = np.minimum(h, MEAN).sum(2) / np.maximum(1, np.maximum(col, REF_TOTAL))
    # Separate shape from amplitude. Point count changes do not imply a new
    # shape. The count and exterior bounds above remain mandatory.
    normalized = h / np.maximum(col, 1)[:, :, None]
    shape = np.minimum(normalized, MEAN / np.maximum(1, REF_TOTAL)[:, :, None]).sum(2)
    base = HEAD & familiar & (shape >= 0.80) & (col >= 0.75 * REF_TOTAL) & (col <= LIMIT)
    base &= ~veto | ((similarity >= 0.90) & (h[:, :, 7:].sum(2) > 0.72 * REF_TOTAL))
    weak = np.zeros_like(grid)
    ground = box(floor)
    if echo.get("edge_enabled") and score.get("low", 0) >= 0.70:
        # The centre and forward neighbour have to be ground-supported.
        # The rear row can be in the scanner's blind strip near x=.6 m.
        covered = (
            (ground[ROI] >= 7)
            & floor[ROI]
            & floor[MID + 1 : MID + 23, MID - 4 : MID + 12]
            & (box(support) >= 40)
        )
        low = LOW & familiar & covered & (col <= LIMIT + 3) & (before[ROI] == u.sum(2))
        low &= ~veto | ((h[:, :, 3:].sum(2) == 0) & (ground[ROI] == 9))
        base |= low
        edge = dense(audit["edge65"], grid.shape)
        for x, y, cap in SIDE:
            key = MID + x, MID + y
            # edge65 contains only 7.5-11 cm points without RGB association.
            if (
                0 < edge[key] <= cap
                and edge[key] == before[key] == grid[key]
                and ground[key] == 9
                and box(before)[key] <= 8
            ):
                weak[key] = grid[key]
    # u excludes RGB-protected points, negative heights and returns beyond
    # the template. The R6.7 grid is unchanged and is saved as a control.
    weak[ROI] = ((u * (~allow)).sum(2) * base).astype(np.int32)
    return weak


class EchoHistory:
    """Require an established reference and limit weak exceptions to short runs."""

    def __init__(self):
        self.history = deque(maxlen=2)

    def clear(self):
        self.history.clear()

    def update(self, floor):
        if not floor.valid or not hasattr(floor, "packet68"):
            self.clear()
            return floor, {"filtered": 0}
        parts, grid, occ, allow = floor.packet68
        weak = weak_bins(parts, grid, allow, floor.info["near_audit"], floor.info)
        if weak is None:
            self.clear()
            return floor, {"filtered": 0, "reason": "RAW_ONLY"}
        previous = sum(self.history) if self.history else 0
        # Require two preceding scans. Keep the third consecutive exception in a cell.
        use = (weak > 0) & (previous < 2) & (len(self.history) >= 2)
        self.history.append(weak > 0)
        reduced = grid.copy()
        reduced -= weak * use
        if (reduced < 0).any():
            raise ValueError("稳定预演的扣除点数越界")
        new = occupancy(reduced.astype(np.float32)) if use.any() else occ
        result = Floor(None)
        result.valid = True
        result.g = floor.g
        result.d = field(new) if use.any() else floor.d
        result.prefer_direct = getattr(floor, "prefer_direct", False)
        result.info = {"status": "OK"}
        stats = {
            "filtered": int((weak * use).sum()),
            "cells": [[int(x) - MID, int(y) - MID] for x, y in np.argwhere(use)],
        }
        if use.any():
            stats["near_m"] = nearest(new)[0]
        return result, stats


class StablePreview:
    """Run the original identity/range gates, then shape only a current valid plan."""

    def __init__(self, cfg, goal):
        self.pid = Planner(cfg, goal)
        self.echo = EchoHistory()
        self.reset()

    def reset(self, keep_geometry=False):
        self.pid.reset()
        if not keep_geometry:
            self.echo.clear()
        self.last = None
        self.recovery = 1
        self.after_block = False
        self.first_clear = None
        self.clear_speed()

    def clear_speed(self):
        self.v = 0.0
        self.w = 0.0
        self.caps = deque(maxlen=8)

    def step(self, r, floor):
        now = r["t_s"]
        key = (r["task"], r.get("target_id"))
        dt = 0.10
        if self.last:
            old, prior = self.last
            if key != old or not 0 < now - prior <= 0.24:
                self.reset(keep_geometry=(key[0] == old[0] and 0 < now - prior <= 0.24))
            else:
                dt = now - prior
        self.last = (key, now)
        if not 0 <= r["gap_ms"] <= 50:
            self.reset()
            return self.pid.step(r, floor)
        stable, meta = self.echo.update(floor)
        r["stability68"] = meta
        if stable.valid:
            if stable is floor:
                copy = Floor(None)
                copy.valid, copy.d, copy.g = True, floor.d, floor.g
                copy.info = {"status": "OK"}
                copy.prefer_direct = getattr(floor, "prefer_direct", False)
                stable = copy
            meta["body"] = bool(stable.d[MID, MID] < RADIUS + 0.04)
            meta.setdefault("near_m", floor.info.get("echo", {}).get("after_m"))
            if isinstance(r.get("range_m"), (int, float)):
                stable.goal_travel = max(0.0, r["range_m"] - self.pid.goal)
        p = self.pid.step(r, stable)
        meta["pre_limit"] = list(p["cmd"])
        if p["why"] in BLOCK or p["route"] in BLOCK:
            self.after_block = True
            self.recovery = 2
        if not p["valid"]:
            self.clear_speed()
            self.first_clear = None
            self.recovery = max(1, self.recovery)
            return p
        if p["route"] in BLOCK:
            self.first_clear = None
        elif self.recovery or self.after_block:
            if self.first_clear is None:
                self.first_clear = now
            if self.recovery or (self.after_block and now - self.first_clear < 0.20):
                self.recovery = max(0, self.recovery - 1)
                self.clear_speed()
                p.update(valid=False, cmd=[0.0, 0.0, 0.0], why="CLEAR_CHECK")
                return p
            self.after_block = False
            self.first_clear = None
        x, y, w = p["cmd"]
        step = min(0.10, dt)
        v = hypot(x, y)
        if v:
            # Slow down immediately. Increase the magnitude along the newly checked
            # ray only. Never blend the old velocity direction into an obstacle.
            while self.caps and now - self.caps[0][0] > 0.45:
                self.caps.popleft()
            self.caps.append((now, v))
            self.v = min(v, self.v + 0.30 * step, min(z[1] for z in self.caps))
            x, y = x * self.v / v, y * self.v / v
        else:
            self.v = 0.0
            self.caps.clear()
        prior = abs(self.w) if self.w * w > 0 else 0.0
        self.w = max(-prior - 0.55 * step, min(prior + 0.55 * step, w))
        p["cmd"] = [round(z, 6) for z in (x, y, self.w)]
        return p


class Metrics:
    def __init__(self):
        self.last = None
        self.stops = 0
        self.switches = 0
        self.total_change = 0.0
        self.forward = 0
        self.counts = Counter()

    def record(self, r, p):
        self.counts[p["why"]] += 1
        x, y, w = p["cmd"]
        moving = x > 0
        self.forward += int(moving)
        if self.last:
            a, b, old, task = self.last
            if task == r["task"]:
                self.stops += int(a > 0 and not moving)
                self.switches += int(old != p["why"])
                self.total_change += hypot(x - a, y - b)
        self.last = x, y, p["why"], r["task"]

    def result(self):
        return dict(
            plans=dict(self.counts),
            forward=self.forward,
            interruptions=self.stops,
            changes=self.switches,
            velocity_variation=round(self.total_change, 4),
        )


def compare(rows, cfg, goal, *, verify=True, collect=None, estimate=False):
    old, new = Planner(cfg, goal), StablePreview(cfg, goal)
    before, after = Metrics(), Metrics()
    count = 0
    for rec in rows:
        row = rec.copy()
        raw = restore_floor(row["path"], estimate=estimate)
        a = old.step(row, raw)
        b = new.step(row, raw)
        log = rec.get("plan67", rec["follow6"])
        if log["why"] == "PROCESS_STALE" or not 0 <= rec["rx_to_result_ms"] <= 180:
            for plan in (a, b):
                plan.update(why="PROCESS_STALE", valid=False, cmd=[0.0, 0.0, 0.0])
            old.reset()
            new.reset()
        if verify:
            for plan, record in [(a, log)] + ([(b, rec["follow6"])] if "plan67" in rec else []):
                if plan["why"] != record["why"] or not np.allclose(plan["cmd"], record["cmd"], atol=2e-5):
                    raise ValueError(f"历史速度复算不一致，帧 {row['seq']}，请核对工程参数")
        before.record(row, a)
        after.record(row, b)
        if collect is not None:
            collect.append((row, a, b))
        count += 1
    print("只读预演复算帧数", count, "历史速度核对", "通过" if verify else "未执行")
    for name, m in [("R6.7", before), ("R6.8", after)]:
        print(
            name,
            "前进帧",
            m.forward,
            "前进中断次数",
            m.stops,
            "状态切换",
            m.switches,
            "速度总变化",
            round(m.total_change, 3),
            dict(m.counts),
        )
    return before.result(), after.result()


def recover_peaks(archive, rows):
    """Recover the fine veto where a legacy recording includes matching raw point samples."""
    import io
    from zipfile import ZipFile
    from audit63 import sparse
    from study65 import density_veto

    names = set(archive.namelist())
    restored = 0
    for r in rows:
        a = r["path"]["near_audit"]
        filename = f"images/{r['seq']:06d}_points.npz"
        if "strict68" in a or filename not in names or restored >= 20:
            continue
        if archive.getinfo(filename).file_size > 12_000_000:
            continue
        raw = io.BytesIO(archive.read(filename))
        with ZipFile(raw) as inner:
            if sum(info.file_size for info in inner.infolist()) > 32_000_000:
                continue
        raw.seek(0)
        with np.load(raw, allow_pickle=False) as packed:
            xyz, height = packed["xyz"], packed["height"]
            if (
                xyz.shape != (height.size, 3)
                or height.ndim != 1
                or height.size > 250000
                or not np.isfinite(xyz).all()
                or not np.isfinite(height).all()
            ):
                continue
            hard = np.zeros(SHAPE[:2], bool)
            veto = density_veto(xyz[(height >= 0.075) & (height <= 0.84)], hard)
        if np.array_equal(veto[:, :9], dense(a["veto65"], SHAPE[:2])[:, :9]):
            a["strict68"] = sparse(hard)
            restored += 1
    return restored


def replay_comparison(archive, rows, cfg, meta):
    goal = float(meta["distance_goal_m"])
    if meta["version"] == "R6.7":
        n = recover_peaks(archive, rows)
        print("有逐点资料的帧", n, "/", len(rows), "。缺失帧分别做两种假设，不是实际运动。")
        print("对照一，无法核对细节的密度异常全部保留。")
        compare(rows, cfg, goal)
        print("对照二，假设缺失的 5 毫米细节没有附加异常。5 厘米栅格和所有其他条件仍逐帧生效。")
        compare(rows, cfg, goal, estimate=True)
    else:
        print("核对同一输入下两版的实际预演计划。")
        compare(rows, cfg, goal)
