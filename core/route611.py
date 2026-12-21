"""Stationary preview and replay. No calls to the robot or the network."""

import numpy as np
from audit63 import dense
from study65 import SHAPE, LIMIT, CAP
from stability68 import CEIL, MEAN, REF_TOTAL, restore_floor
from route610 import LocalEcho, RoutePreview, local_proposal, Summary, finish
from self610 import PREVIEW_PEAK_LIMIT, recover
from path6 import MID, CELL

# One 5 cm column beyond the previous central template, in body coordinates.
# Only its already modelled 32.5-42.5 cm shoulder can be reclassified.
TIP = 9, 4
AT = MID + 9, MID
TEMPLATE = MEAN[TIP] / REF_TOTAL[TIP]
UPPER = CEIL[TIP].copy()
UPPER[7] = max(UPPER[7], np.ceil(MEAN[TIP][7] + 4 * np.sqrt(MEAN[TIP][7])))


def tip_signature(f):
    """Reject a new height, a drop, a new peak or an unexplained residue."""
    (plane, hist, usable, support, before, floor), grid, _, allow = f.packet68
    a = f.info["near_audit"]
    counts = hist[TIP]
    n = int(counts.sum())
    if not 0.75 * REF_TOTAL[TIP] <= n <= LIMIT[TIP]:
        return False
    if (counts > UPPER).any() or (counts[MEAN[TIP] == 0] > 0).any():
        return False
    if before[AT] != n or not np.array_equal(counts, usable[TIP]):
        return False
    if not np.all(floor[MID + 8 : MID + 11, MID - 1 : MID + 2]):
        return False
    if np.minimum(counts / n, TEMPLATE).sum() < 0.85:
        return False
    # Profile of the dense central tower immediately behind this column.
    anchor = hist[8, 4]
    if not 0.85 * REF_TOTAL[8, 4] <= anchor.sum() <= LIMIT[8, 4]:
        return False
    if np.minimum(anchor / anchor.sum(), MEAN[8, 4] / REF_TOTAL[8, 4]).sum() < 0.92:
        return False
    if dense(a["veto65"], SHAPE[:2])[TIP] or dense(a["detail69"]["peak"], SHAPE[:2])[TIP]:
        return False
    return True


class ProfileEcho(LocalEcho):
    def __init__(self, limit=PREVIEW_PEAK_LIMIT, use_tip=True):
        super().__init__()
        self.limit = limit
        self.use_tip = use_tip
        self.last_tip = []
        self.source = None

    def clear(self):
        super().clear()
        self.last_tip = []

    def propose(self, f):
        proposal = local_proposal(f, self.limit, spread=self.use_tip)
        if proposal is None or "detail69" not in f.info["near_audit"] or not self.use_tip:
            self.last_tip = []
            return proposal
        if not tip_signature(f):
            self.last_tip = []
            return proposal
        if self.now is None or (self.last_tip and not 0 < self.now - self.last_tip[-1] <= 0.18):
            self.last_tip = []
        if self.now is None:
            return proposal
        self.last_tip = (self.last_tip + [self.now])[-3:]
        if len(self.last_tip) < 3 or self.now - self.last_tip[0] < 0.12:
            return proposal
        weak, fixed, _, strong = proposal
        _, grid, _, allow = f.packet68
        remaining = f.packet68[0][2][TIP] * ~allow[TIP]
        # A single upper layer over the old threshold by >=10 rolls the
        # entire column back. Restore only bins eligible under the original
        # low-layer limits. Never clear a newly occupied height.
        isolated_upper = (
            remaining[7] >= CAP[TIP][7] + 10
            and np.all(remaining[:7] <= CAP[TIP][:7])
            and not remaining[8:].any()
            and grid[AT] == remaining.sum()
        )
        # The neighbour checks in TemporalEcho still apply.
        if (
            not strong[AT]
            and grid[AT] > 0
            and (remaining[7:9].sum() == grid[AT] or isolated_upper)
            and remaining.sum() == grid[AT]
        ):
            weak[AT] = grid[AT]
            fixed[AT] = True
            self.source = int(grid[AT])
        return proposal

    def update(self, f):
        self.source = None
        stable, meta = super().update(f)
        meta["tip_history"] = len(self.last_tip)
        meta["tip_subtracted"] = self.source if self.source and [9, 0] in meta.get("fixed", []) else 0
        meta["peak_limit"] = self.limit
        if self.current_map is not None:
            # Local, current occupancy only. Positive lateral coordinates point left.
            ids = np.argwhere(self.current_map) - MID
            in_front = ids[(ids[:, 0] >= 0) & (ids[:, 0] <= 24) & (np.abs(ids[:, 1]) <= 12)]
            sort = np.argsort((in_front**2).sum(1))
            meta["occupied_xy_m"] = (in_front[sort[:16]] * CELL).round(3).tolist()
        return stable, meta


class Preview611(RoutePreview):
    def __init__(self, cfg, goal, limit=PREVIEW_PEAK_LIMIT, use_tip=True):
        super().__init__(cfg, goal)
        self.echo = ProfileEcho(limit, use_tip)

    def step(self, row, floor):
        cached = row.pop("stability610", None)
        result = super().step(row, floor)
        row["stability611"] = row.pop("stability610")
        if cached is not None:
            row["stability610"] = cached
        return result


def replay(archive, rows, cfg, goal, version):
    # Previous captures did not compare all candidate peaks. Recheck
    # only raw snapshots with matching peak maps, without guessing missing XYZ.
    if version in ("R6.9", "R6.10"):
        for r in rows:
            a = r["path"]["near_audit"]
            if not a.get("self610") and any(
                16 < v <= PREVIEW_PEAK_LIMIT for v in a.get("detail69", {}).get("peak", [[], []])[1]
            ):
                a.pop("self610", None)
    if version != "R6.11":
        recover(archive, rows, PREVIEW_PEAK_LIMIT, spread=True)
    model = Preview611(cfg, goal)
    m = Summary()
    for rec in rows:
        r = rec.copy()
        p = model.step(r, restore_floor(r["path"]))
        log = rec["follow6"]
        if log["why"] in ("PROCESS_STALE", "SESSION_END") or not 0 <= rec["rx_to_result_ms"] <= 180:
            finish([p], "SESSION_END" if log["why"] == "SESSION_END" else "PROCESS_STALE")
            model.reset()
        if version == "R6.11" and (
            any(p[k] != log[k] for k in ("why", "route", "valid"))
            or not np.allclose(p["cmd"], log["cmd"], atol=2e-5)
        ):
            raise ValueError(f"预演结果复算差异，帧 {r['seq']}")
        m.record(r, p)
    print("R6.11 前进帧", m.forward, "运行中中断", m.operating_stops, "状态切换", m.switches, dict(m.counts))
    return m.result()
