"""AS2 R6.10. Static, read-only preview and deterministic report replay.

Do not modify the original grid. Treat support below the plane separately
from positive template points. A clear direction is a reference only. Every
nonzero plan has to pass the current scan and the original target gates.
"""

from math import degrees, tan
import numpy as np
from audit63 import dense
from path6 import Floor, MID, indices
from stability68 import ROI, MEAN, REF_TOTAL, CEIL, EXTERIOR, Metrics, restore_floor
from temporal69 import candidates, TemporalEcho, TemporalPreview, HEAD, I, J
from study65 import CAP, SHAPE, MEAN as REF65, LIMIT, box


def margin(values):
    # Quantisation/count scatter only inside a previously seen bin.
    return values + np.minimum(8, np.ceil(0.5 * np.sqrt(values)))


def local_proposal(f, limit=25, spread=False):
    base = candidates(f, local=True)
    if base is None:
        return None
    audit = f.info["near_audit"]
    if "detail69" not in audit:
        return base
    weak, fixed, pending, strong = base
    (plane, h, u, support, before, fl), grid, occ, allow = f.packet68
    drops = dense(audit["detail69"]["drop"], grid.shape)
    # A supported drop or any novel column remains in the current grid.
    # Only positive points that were eligible for template review count below.
    peak = dense(audit["detail69"]["peak"], SHAPE[:2])
    strict = dense(audit["strict68"], SHAPE[:2]).astype(bool)
    available = (u * ~allow).sum(2)
    col = h.sum(2)
    profile = h / np.maximum(1, col[:, :, None])
    match = np.minimum(profile, MEAN / np.maximum(1, REF_TOTAL[:, :, None])).sum(2)
    ext = np.where(I[:, :, None] == 7, EXTERIOR, np.maximum(EXTERIOR, CAP))
    # Similarity is required in addition to per-bin caps and total counts.
    head = HEAD & (match >= 0.93) & (col >= 0.85 * REF_TOTAL) & (col <= LIMIT)
    head &= (h[:, :, 7:].sum(2) >= 0.70 * REF_TOTAL) & ((h == 0) | (MEAN > 0)).all(2)
    head &= (h <= margin(np.maximum(CEIL, CAP))).all(2) & (u <= margin(ext)).all(2)
    head &= (h[:, :, :7] <= np.maximum(CEIL, CAP)[:, :, :7]).all(2) & (u[:, :, :7] <= ext[:, :, :7]).all(2)
    # Bounded fluctuations in historical side/outer bins. No unseen bin,
    # no peak, no low-bin extension, no change when a second height is anomalous.
    prior = ((I >= 9) & (I <= 10) & (abs(J - 4) <= 3)) | ((I >= 5) & (I <= 7) & (J - 4 >= 4) & (J - 4 <= 5))
    extra = (h - CAP).clip(min=0)
    fringe = prior & (peak == 0) & (col <= LIMIT) & (extra.sum(2) <= 1)
    fringe &= (extra[:, :, :5].sum(2) == 0) & ((h == 0) | (CAP > 0)).all(2) & (available <= 4)
    # An isolated low return in a previously measured ground band may be
    # reviewed only with a fully observed 3x3 floor and no new height.
    ground = (I >= 13) & (I <= 20) & (abs(J - 4) <= 4) & (box(fl)[ROI] == 9) & (box(support) >= 40)
    ground &= f.info["echo"].get("edge_enabled", False) and f.info["echo"]["scores"].get("low", 0) >= 0.70
    ground &= (before[ROI] == u.sum(2)) & (h[:, :, 4:].sum(2) == 0) & (peak <= 4) & ~strict
    ground &= ((h == 0) | (REF65 > 0)).all(2) & (h <= margin(CEIL)).all(2)
    ground &= (col <= np.maximum(5, LIMIT)) & (available <= 12)
    # Release the high-density veto only for independently matched 3-D
    # shapes, including the original per-column height and count checks.
    if audit.get("self610"):
        from self610 import matched

        own = (
            matched(audit, peak, limit, spread)
            & head
            & (match >= 0.95)
            & (grid[ROI] == available)
            & (drops[ROI] == 0)
        )
        strong[ROI] &= ~own
        fixed[ROI] |= own
    soft = (head | fringe | ground) & ~strong[ROI] & (grid[ROI] == available + drops[ROI])
    weak[ROI] = np.maximum(weak[ROI], available * soft)
    if np.any(weak + drops > grid):
        raise ValueError("落差与可复核回波计数冲突")
    return weak, fixed, pending, strong


def low_edge_only(f, stable):
    """Is a short verified direct ray being outscored solely by a sparse low band?
    Do not modify any cells or the collision distance to get this preference.
    """
    if not hasattr(f, "packet68") or f.info.get("rgb", {}).get("overlap", 1):
        return False
    if f.info.get("echo", {}).get("reference") != "C":
        return False
    parts, grid, _, _ = f.packet68
    _, h, u, _, pre, fl = parts
    audit = f.info["near_audit"]
    front = np.s_[MID + 1 : MID + 26, MID - 11 : MID + 12]
    i, j = np.nonzero(stable.d[front] == 0)
    if len(i) == 0 or len(i) > 6:
        return False
    x = i + 1
    y = j - 11
    if not ((x >= 21) & (x <= 22) & (abs(y) <= 4)).all():
        return False
    k = x + MID, y + MID
    if not ((grid[k] <= 12) & (box(pre)[k] <= 20) & (box(fl)[k] >= 7)).all():
        return False
    edge = dense(audit["edge65"], grid.shape)
    for i, j in zip(x, y):
        loc = MID + i, MID + j
        if i == 22:
            if not edge[loc] == grid[loc] == pre[loc]:
                return False
        elif h[i, j + 4, 3:].any() or u[i, j + 4, 2] != pre[loc]:
            return False
    return True


class Reference:
    def __init__(self):
        self.centered = True
        self.offset = None
        self.return_count = 0
        self.info = {}

    def target(self, bearing):
        pixels = abs(540 * tan(bearing))
        self.centered = pixels <= (29 if self.centered else 17)
        return 0.0 if self.centered else bearing


class RouteFloor(Floor):
    def __init__(self, base, reference, source=None):
        super().__init__(None)
        self.reference = reference
        self.source = source
        self.valid = base.valid
        self.d, self.g = base.d, base.g
        self.info = {"status": "OK"}
        self.prefer_direct = getattr(base, "prefer_direct", False)

    def choose(self, bearing, last, travel=True):
        ref = self.reference
        current = ref.target(bearing)
        direct = float(np.clip(0.60 * current, -0.32, 0.32))
        ref.info["reference_deg"] = round(degrees(direct), 3)
        initial = super().choose(current, last, travel)
        route, angle, reach = initial
        if route not in ("DIRECT", "DETOUR"):
            ref.offset = None
            ref.return_count = 0
            return initial
        options = self.info["routes_deg_m"]
        ref.info["rays"] = options
        # Exact radians, not rounded display angles, so only tested rays are used.
        rays = np.unique(np.clip(direct + np.radians([0, -15, 15, -30, 30, -45, 45, -55, 55]), -0.94, 0.94))
        if len(rays) != len(options):
            raise ValueError("候选路径数量不一致")
        direct_idx = int(np.argmin(np.abs(rays - direct)))
        forward = options[direct_idx][1]
        ref.info.update(direct_reach=forward, scored=route)
        # Prefer a valid short direct segment while following a centred person.
        # The previous route cannot create free space. A blocked ray is never reused.
        if (
            route == "DETOUR"
            and forward >= 0.56
            and ref.centered
            and self.source is not None
            and low_edge_only(self.source, self)
        ):
            ref.info["low_band"] = True
            route, angle, reach = "DIRECT", direct, forward
        if (
            ref.offset is not None
            and abs(ref.offset) > 0.05
            and self.source is not None
            and self.source.info.get("rgb", {}).get("overlap", 1) == 0
        ):
            prev = int(np.argmin(abs(rays - (direct + ref.offset))))
            prior = options[prev][1]
            if abs(rays[prev] - direct - ref.offset) < 0.06 and prior >= 0.56:
                if route == "DIRECT":
                    ref.return_count += 1
                else:
                    ref.return_count = 0
                if ref.return_count < 2 and (route == "DIRECT" or prior + 0.16 >= reach):
                    route, angle, reach = "DETOUR", float(rays[prev]), prior
        ref.offset = angle - direct
        if route == "DIRECT":
            ref.return_count = 0
        ref.info.update(selected_deg=round(degrees(angle), 3), chosen=route)
        return route, angle, reach


class LocalEcho(TemporalEcho):
    def __init__(self):
        super().__init__()
        self.ref = Reference()
        self.current_map = None

    def propose(self, f):
        return local_proposal(f)

    def update(self, f):
        self.current_map = None
        stable, meta = super().update(f)
        if not stable.valid:
            self.ref = Reference()
            return stable, meta
        self.ref.info = {}
        meta["path"] = self.ref.info
        a = f.info.get("near_audit", {}).get("detail69", {})
        meta["below"] = int(sum(a.get("drop", [[], []])[1]))
        self.current_map = stable.d == 0
        return RouteFloor(stable, self.ref, f), meta


class RoutePreview(TemporalPreview):
    def __init__(self, cfg, goal):
        super().__init__(cfg, goal)
        from self610 import reference

        reference()
        self.echo = LocalEcho()

    def display(self, f):
        if self.echo.current_map is None or not f.valid or f.capture_input is None:
            return f.overlay
        from camera62 import overlay_points

        x, y, _ = f.cells
        return overlay_points(f.capture_input[-1], x, y, self.echo.current_map, indices)

    def reset(self, keep_geometry=False):
        super().reset(keep_geometry)
        if isinstance(self.echo, LocalEcho):
            self.echo.ref = Reference()

    def step(self, r, floor):
        self.echo.current_map = None
        prev = r.pop("stability69", None)
        result = super().step(r, floor)
        info = r.pop("stability69")
        if prev is not None:
            r["stability69"] = prev
        r["stability610"] = info
        if "path" not in info or not info["path"]:
            self.echo.ref = Reference()
        return result


class Summary(Metrics):
    """Count switches between successive forward plans, separately from holds."""

    def __init__(self):
        super().__init__()
        self.route = None
        self.routes = 0
        self.operating_stops = 0

    def record(self, r, p):
        moving = p["cmd"][0] > 0
        old = self.stops
        super().record(r, p)
        terminal = p["why"] == "SESSION_END" or (
            p["why"] == "PROCESS_STALE" and 0 <= r["rx_to_result_ms"] < 180
        )
        if not terminal:
            self.operating_stops += self.stops - old
        if moving and self.route is not None and self.route[0] == r["task"]:
            self.routes += int(self.route[1] != p["route"])
        self.route = (r["task"], p["route"]) if moving else None

    def result(self):
        return dict(
            super().result(), in_run_interruptions=self.operating_stops, heading_mode_changes=self.routes
        )


def finish(plans, why):
    for plan in plans:
        plan.update(why=why, valid=False, cmd=[0.0, 0.0, 0.0])


def compare(rows, cfg, goal, collect=None):
    old, trial = TemporalPreview(cfg, goal), RoutePreview(cfg, goal)
    before, after = Summary(), Summary()
    for rec in rows:
        row = rec.copy()
        source = restore_floor(row["path"])
        a = old.step(row, source)
        b = trial.step(row, source)
        log = rec.get("plan69", rec["follow6"])
        if log["why"] in ("PROCESS_STALE", "SESSION_END") or not 0 <= rec["rx_to_result_ms"] <= 180:
            finish((a, b), log["why"] if log["why"] == "SESSION_END" else "PROCESS_STALE")
            old.reset()
            trial.reset()
        checks = [(a, log)]
        if "plan69" in rec:
            checks.append((b, rec.get("plan610", rec["follow6"])))
        for plan, record in checks:
            if any(plan[k] != record[k] for k in ("why", "route", "valid")) or not np.allclose(
                plan["cmd"], record["cmd"], atol=2e-5
            ):
                raise ValueError(f"方向、状态或速度复算差异，帧 {rec['seq']}")
        before.record(row, a)
        after.record(row, b)
        if collect is not None:
            collect.append((row, a, b))
    print("已逐帧核对有记录的预演方向类别、状态和速度，帧数", len(rows))
    for name, m in [("R6.9", before), ("R6.10", after)]:
        print(
            name,
            "前进帧",
            m.forward,
            "运行中中断",
            m.operating_stops,
            "含结束帧中断",
            m.stops,
            "状态切换",
            m.switches,
            "连续前进时直行与绕行切换",
            m.routes,
            dict(m.counts),
        )
    return before.result(), after.result()
