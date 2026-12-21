"""AS2 stationary preview only. Classify bounded template disagreements before planning.

No motion or SDK imports. The R6.7 grid is never modified. History belongs to
one preview, contains only past samples, and is invalidated on lost evidence.
"""

from collections import deque

import numpy as np
from audit63 import dense, sparse
from path6 import MID, Floor, field, nearest, occupancy, counts
from stability68 import MEAN, REF_TOTAL, CEIL, EXTERIOR, ROI, StablePreview, Metrics, restore_floor, weak_bins
from study65 import CAP, LIMIT, SHAPE, MEAN as REF65, box, _keys
from preview66 import TOP

I, J = np.indices(SHAPE[:2])
HEAD = (I >= 7) & (I <= 8) & (abs(J - 4) <= 1)
LOW = (I >= 11) & (I <= 13) & (abs(J - 4) <= 3)
# The previous tip table has two positions. Only accept the immediately
# neighbouring upper bins observed on previous static captures as well.
TIPS = np.union1d(
    TOP, _keys(np.array([[0.375, -0.035, 0.220], [0.375, -0.040, 0.220], [0.380, -0.040, 0.220]]))
)


def capture(f):
    """Separate positive upper returns and negative heights for future audits."""
    if not f.valid or not hasattr(f, "packet68"):
        return
    a = f.info["near_audit"]
    x, y, h = f.cells
    pos, _, drop, plane, _ = f.capture_input
    inside = (x > 0.30) & (x < 0.70) & (np.abs(y) < 0.23)
    top = np.flatnonzero(pos & inside & (h >= 0.525))
    below = np.flatnonzero(drop & inside)
    xyz = np.column_stack((x[top], y[top], plane[0] * x[top] + plane[1] * y[top] + plane[2] + h[top]))
    tip = top[np.isin(_keys(xyz), TIPS)]

    def histogram(idx):
        return counts(x[idx], y[idx]).astype(np.int32)

    # Matched R6.6 tips have already been removed, except in vetoed columns.
    reported = histogram(tip)
    (_, _, u, _, pre, _), grid, _, allow = f.packet68
    for i in (7, 8):
        ij = MID + i, MID - 1
        removed = pre[ij] - grid[ij] - int((u[i, 3] * allow[i, 3]).sum())
        reported[ij] -= removed
    if (reported < 0).any():
        raise ValueError("重复扣除顶部回波")
    a["detail69"] = dict(
        top=sparse(histogram(top)),
        drop=sparse(histogram(below)),
        tip=sparse(reported),
        peak=f.info["near_audit"].pop("peak69", [[], []]),
    )
    from self610 import live

    if any(n > 16 for n in a["detail69"]["peak"][1]):
        ids = np.flatnonzero(pos & (x > 0.36) & (x < 0.45) & (np.abs(y) < 0.08))
        local = np.column_stack(
            (x[ids], y[ids], plane[0] * x[ids] + plane[1] * y[ids] + plane[2] + h[ids])
        ).astype(np.float32)
        live(local, a)
    else:
        a["self610"] = []
    # Keep only local out-of-table measurements, capped. Never used for past decisions.
    ids = np.r_[below, top]
    a["detail69"]["xyz_height_mm"] = (
        np.rint(1000 * np.column_stack((x[ids[:40]], y[ids[:40]], h[ids[:40]]))).astype(int).tolist()
    )


def candidates(f, *, local=False):
    parts, grid, _, allow = f.packet68
    plane, h, u, support, pre, fl = parts
    audit = f.info["near_audit"]
    weak = weak_bins(parts, grid, allow, audit, f.info)
    if weak is None or "strict68" not in audit:
        return None
    veto = dense(audit["veto65"], SHAPE[:2]).astype(bool)
    strict = dense(audit["strict68"], SHAPE[:2]).astype(bool)
    if (strict & ~veto).any():
        return None
    fine = audit.get("detail69")
    # Historical data contains strict68 but no peak magnitude. Never assume
    # that unclassified high points are known tips in those files.
    strong = np.zeros_like(grid, bool)
    tip = np.zeros_like(grid)
    if fine is not None:
        strong[ROI] = dense(fine["peak"], SHAPE[:2]) > 16
        low = dense(fine["drop"], grid.shape)
        high = dense(fine["top"], grid.shape)
        tip = dense(fine["tip"], grid.shape)
        if (tip > high).any() or (tip + low > grid).any():
            raise ValueError("近场正负高度计数异常")
        if not local and (low > 0).any():
            return None
        if tip.sum() > 4:
            tip.fill(0)
    col = h.sum(2)
    norm = h / np.maximum(1, col[:, :, None])
    shape = np.minimum(norm, MEAN / np.maximum(1, REF_TOTAL[:, :, None])).sum(2)
    # Require both the reference shape and counts within an observed height
    # envelope. Column 7 straddles the body edge, so keep its own exterior cap.
    ceiling = np.maximum(CEIL, CAP)
    ext = np.where(I[:, :, None] == 7, EXTERIOR, np.maximum(EXTERIOR, CAP))
    bounded = (h <= ceiling).all(2) & (u <= ext).all(2) & ((h == 0) | (MEAN > 0)).all(2)
    head = HEAD & bounded & (shape >= 0.91) & (col >= 0.79 * REF_TOTAL) & (col <= LIMIT)
    head &= h[:, :, 7:].sum(2) >= 0.70 * REF_TOTAL
    # Non-strict veto in a head column is only a previously catalogued 5 mm
    # peak within its count envelope. Treat it as part of that fixed template.
    known = head & veto & ~strict
    available = (u * ~allow).sum(2).astype(grid.dtype)
    # A narrow row on the edge of the ground template. Require repeated
    # height support from R6.5, a measured floor and no foreign heights.
    ground = box(fl)[ROI]
    ref = REF65.sum(2)
    overlap = np.minimum(h, REF65).sum(2) / np.maximum(1, np.maximum(col, ref))
    floor = LOW & veto & (ref >= 10) & (overlap >= 0.84) & (h <= CAP).all(2)
    floor &= (
        (h[:, :, 4:].sum(2) == 0) & (u.sum(2) == pre[ROI]) & (ground >= 7) & fl[ROI] & (box(support) >= 40)
    )
    floor &= f.info["echo"].get("edge_enabled", False) and f.info["echo"]["scores"].get("low", 0) >= 0.70
    weak[ROI] = np.maximum(weak[ROI], available * (head | floor))
    weak[ROI] += tip[ROI] * head
    weak[strong] = 0
    fixed = np.zeros_like(grid, bool)
    fixed[ROI] = known & (tip[ROI] == 0)
    residual = grid[ROI] - available
    pending = np.zeros_like(grid, bool)
    pending[ROI] = HEAD & (residual > tip[ROI])
    if (weak > grid).any():
        raise ValueError("可复核点数越界")
    return weak, fixed, pending, strong


def cells(mask):
    return (np.argwhere(mask) - MID).tolist()


def motion_chain(a, b, c):
    """Three successive hits with similar direction, including skipped cells."""
    out = np.zeros_like(c)
    if not (a.any() and b.any() and c.any()):
        return out
    end = np.argwhere(c)
    # Restrict search to positions reachable in two steps from these candidates.
    lo = np.maximum(0, end.min(0) - 6)
    hi = end.max(0) + 7
    window = np.s_[lo[0] : hi[0], lo[1] : hi[1]]
    start = np.argwhere(a[window]) + lo
    for pos in np.argwhere(b[window]) + lo:
        v = pos - start
        w = end - pos
        valid_v = (np.max(np.abs(v), axis=1) <= 3) & (v != 0).any(1)
        valid_w = (np.max(np.abs(w), axis=1) <= 3) & (w != 0).any(1)
        if not (valid_v.any() and valid_w.any()):
            continue
        v = v[valid_v]
        for i in np.flatnonzero(valid_w):
            if ((v @ w[i] > 0) & (np.max(abs(v - w[i]), axis=1) <= 1)).any():
                out[tuple(end[i])] = True
    return out


class TemporalEcho:
    def __init__(self):
        self.samples = deque(maxlen=4)
        self.now = None

    def clear(self):
        self.samples.clear()

    def propose(self, f):
        return candidates(f)

    def update(self, f):
        if not f.valid or not hasattr(f, "packet68"):
            self.clear()
            return f, dict(filtered=0, reason="NO_PAIR")
        proposal = self.propose(f)
        if proposal is None:
            self.clear()
            return f, dict(filtered=0, reason="RAW_ONLY")
        _, grid, occ, _ = f.packet68
        weak, fixed, pending, strong = proposal
        if self.now is None:
            raise ValueError("缺少当前帧时刻")
        if self.samples and not 0 < self.now - self.samples[-1][0] <= 0.18:
            self.clear()
        while self.samples and self.now - self.samples[0][0] > 0.52:
            self.samples.popleft()
        hit = (weak > 0) & occ & ~fixed
        history = [item[1] for item in self.samples]
        ready = len(history) >= 2 and self.now - self.samples[-2][0] >= 0.12
        votes = np.sum(history + [hit], axis=0, dtype=np.int16)
        flips = np.zeros_like(votes)
        for a, b in zip(history, history[1:] + [hit]):
            flips += a ^ b
        stable = hit & (votes >= 4)
        moving = np.zeros_like(hit)
        if ready:
            stable |= hit & history[-1] & history[-2]
            moving = motion_chain(self.samples[-2][2], self.samples[-1][2], hit)
        # Both an unmodelled neighbouring cluster and an approaching track
        # defeat weak subtraction. No deletion of out-of-histogram residuals.
        remaining = grid - weak
        guard = occupancy(remaining.astype(np.float32)) | strong
        keep = stable | moving | (box(guard) > 0)
        use = (weak > 0) & ~keep & ready
        self.samples.append((self.now, hit, hit | guard))
        adjusted = grid - weak * use
        new = occupancy(adjusted.astype(np.float32)) if use.any() else occ
        info = dict(
            filtered=int((weak * use).sum()),
            cells=cells(use),
            fixed=cells(use & fixed),
            confirmed=cells(stable),
            moving=cells(moving),
            flashing=cells(hit & (flips >= 3)),
            pending=cells(pending & new),
            strong=cells(strong & occ),
            history=len(history),
            sampled69="detail69" in f.info["near_audit"],
        )
        if not use.any():
            return f, info
        result = Floor(None)
        result.g = f.g
        result.valid = True
        result.d = field(new)
        result.info = {"status": "OK"}
        result.prefer_direct = getattr(f, "prefer_direct", False)
        info["near_m"] = nearest(new)[0]
        return result, info


class TemporalPreview(StablePreview):
    def __init__(self, cfg, goal):
        super().__init__(cfg, goal)
        self.echo = TemporalEcho()

    def step(self, r, floor):
        self.echo.now = r["t_s"]
        current = r.copy()
        current.pop("stability68", None)
        plan = super().step(current, floor)
        r["stability69"] = current.get("stability68", {})
        r["follow6"] = plan
        return plan


def compare(rows, cfg, goal, collect=None):
    old, new = StablePreview(cfg, goal), TemporalPreview(cfg, goal)
    before, after = Metrics(), Metrics()
    for rec in rows:
        row = rec.copy()
        raw = restore_floor(row["path"])
        a = old.step(row, raw)
        b = new.step(row, raw)
        log = rec.get("plan68", rec["follow6"])
        if log["why"] == "PROCESS_STALE" or not 0 <= rec["rx_to_result_ms"] <= 180:
            for p in (a, b):
                p.update(why="PROCESS_STALE", valid=False, cmd=[0.0, 0.0, 0.0])
            old.reset()
            new.reset()
        checks = [(a, log)]
        if "plan68" in rec:
            checks.append((b, rec["follow6"]))
        for plan, record in checks:
            if plan["why"] != record["why"] or not np.allclose(plan["cmd"], record["cmd"], atol=2e-5):
                raise ValueError(f"预演计划核对不一致，帧 {rec['seq']}")
        before.record(row, a)
        after.record(row, b)
        if collect is not None:
            collect.append((row, a, b))
    print("核对历史计划和速度通过，复算帧数", len(rows))
    seen = [r for r in rows if r.get("target_id") is not None]
    if seen and len({(r["task"], r.get("target_id")) for r in seen}) == 1:

        def event_lengths():
            k = 0
            for r in rows:
                if r.get("target_id") is not None and r.get("plan68", r["follow6"])["why"] == "BODY_BLOCKED":
                    k += 1
                elif k:
                    yield k
                    k = 0
            if k:
                yield k

        lengths = list(event_lengths())
        print(
            "R6.8 有目标时的近身阻挡段数",
            len(lengths),
            "单帧",
            lengths.count(1),
            "两帧",
            lengths.count(2),
            "三帧及以上",
            sum(x >= 3 for x in lengths),
        )
    if rows and "plan68" not in rows[0]:
        print("历史报告缺少分离的落差、顶部点和密度峰幅度。未分类的点保留，新版峰值附加保护无法回算。")
    for name, m in [("R6.8", before), ("R6.9", after)]:
        print(
            name,
            "前进帧",
            m.forward,
            "前进中断次数",
            m.stops,
            "状态切换",
            m.switches,
            "平移速度总变化",
            round(m.total_change, 4),
            dict(m.counts),
        )
    return before.result(), after.result()
