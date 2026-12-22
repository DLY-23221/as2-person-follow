"""Odom-aligned costmap. Coordinates in metres. First array axis is x."""

from collections import deque
import math
import numpy as np
import cv2
from scipy.spatial import cKDTree

PAIRS = [
    np.array(k, np.uint8)
    for k in (
        [[1, 0, 0], [0, 0, 0], [0, 0, 1]],
        [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
        [[0, 0, 0], [1, 0, 1], [0, 0, 0]],
        [[0, 1, 0], [0, 0, 0], [0, 1, 0]],
    )
]
D = 0.05
M = 80
N = 2 * M + 1
L = 0.40
PASSAGE = 0.42
B = PASSAGE / 2
A = math.pi / 8


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def wrap(a):
    return math.remainder(a, math.tau)


def rounded(p):
    return np.rint(p / D).astype(int)


def unique(a):
    return np.unique(a, axis=0)


def inside(idx):
    return ((idx >= 0) & (idx < N)).all(axis=1)


def scatter(grid, idx, value):
    if len(idx):
        grid[tuple(idx[inside(idx)].T)] = value


def distances(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) * D


class Observations:
    """Independent positive/negative coverage for each current patch in ten distinct scans.
    A changing class or a shifted whole-group centroid cannot by itself reset the wall.
    Do not chain a drifting nearest match. Never count cells as raw lidar points.
    """

    def __init__(self):
        self.prev = None
        self.series = deque(maxlen=9)

    def update(self, r, pose_only=False):
        d = r["path"]
        p = np.array(d["odom30"], float)
        t = r["t_s"]
        n = r["seq"]
        ns = d["scan_ns"]
        epoch = d["map47"]["epoch"]
        if not np.isfinite([*p, t, ns]).all() or ns <= 0:
            raise ValueError("invalid pose/clock")
        reset = self.prev is None
        if self.prev:
            last, k, stamp, ep, q = self.prev
            reset = (
                ep != epoch
                or bool(d["map47"].get("reset"))
                or t <= last
                or ns <= stamp
                or n <= k
                or t - last > 0.35
                or np.linalg.norm(p[:2] - q[:2]) > 0.27
                or abs(wrap(p[2] - q[2])) > 0.22
            )
            if (
                reset
                or n != k + 1
                or not 0.04 <= t - last <= 0.165
                or not 40_000_000 <= ns - stamp <= 165_000_000
            ):
                self.series.clear()
        self.prev = t, n, ns, epoch, p
        self.tentative = np.empty((0, 2))
        self.bulk = self.other = self.tentative
        self.source62 = np.empty(0, bool)
        if pose_only:
            # Keep synchronised pose continuity, never count an expired scan as evidence.
            self.series.clear()
            return p, self.tentative, self.tentative, reset, 0
        a = d["evidence19"]
        items = []
        groups = []
        vertical = []
        for g in a["clusters"]:
            if g["points"] < 100 or not g["cells"]:
                continue
            cells = np.asarray(g["cells"], float)
            xy = cells * D @ rot(p[2]).T + p[:2]
            heights = g.get("cell_height_mm63")
            if heights is None:
                # Legacy reports only logged the group centre.
                z = np.full(len(xy), g["centre_mm"][2] / 1000.)
            else:
                z = np.asarray(heights, float) / 1000.
                if z.shape != (len(xy),):
                    raise ValueError("inconsistent cell heights")
            if not np.isfinite(z).all():
                raise ValueError("invalid obstacle height")
            if g.get("kind42") == "WALL" and g["sign"] == 1:
                vertical.append(xy)
            groups.append(g)
            items.append(
                np.column_stack([xy, z, np.full(len(xy), 3 if g.get("kind42")=="EDGE" else g["sign"])])
            )
        x = np.vstack(items) if items else np.empty((0, 4))
        # xyz support within 8 cm, sign separation is 2 m in the index
        ok = np.ones(len(x), bool) if len(self.series) == 9 else np.zeros(len(x), bool)
        for tree, _ in self.series:
            if not ok.any():
                break
            ok[ok] = np.isfinite(tree.query(x[ok], distance_upper_bound=0.08)[0])
        supported = ok.copy()
        # Only add persistent patches corroborated by a fitted wall. Large merged
        # BULK clusters include secondary reflections. Never extend a wall to all of them.
        wall = np.vstack(vertical) if vertical else np.empty((0, 2))
        if ok.any():
            prior_walls = np.vstack([q for _, q in self.series] + [wall])
            ok[ok] = np.isfinite(
                cKDTree(prior_walls).query(x[ok, :2], distance_upper_bound=0.055)[0]
            ) & (x[ok, 3] == 1)
        self.series.append((cKDTree(x), wall))
        # Audit upstream group invariants before applying independent patch-level evidence.
        legacy = set()
        for g in a["clusters"]:
            if g["decision"] == "CONFIRMED":
                if g["points"] < 100 or g["count"] < 10:
                    raise ValueError("invalid confirmation")
                if g.get("soft"):
                    continue
                legacy.update(map(tuple, g["cells"]))
        if set(map(tuple, a["confirmed"])) != legacy:
            raise ValueError("inconsistent occupancy")
        # Full group confirmation alone cannot authorize a new distant protrusion.
        # Only split a positive group when a persistent core exists. Independent
        # clusters, negative obstacles and fully moving groups retain the old decision.
        keep = ok.copy()
        pending = np.zeros(len(x), bool)
        start = 0
        for group, part in zip(groups, items):
            sl = slice(start, start + len(part))
            start += len(part)
            if group["decision"] != "CONFIRMED":
                continue
            support = supported[sl]
            if group["sign"] < 0 or not support.any():
                keep[sl] = True
                continue
            keep[sl] = support
            pending[sl] = ~support
        self.tentative = x[pending, :2]
        bulk = np.repeat(
            [
                g["sign"] > 0
                and bool(g.get("soft"))
                and g["decision"] == "CONFIRMED"
                for g in groups
            ],
            np.asarray([len(i) for i in items], int),
        ).astype(bool)
        hard = keep & ~bulk
        hits = x[hard, :2]
        self.source62 = np.repeat(
            [
                group.get("kind42") in ("BULK", "BRANCH", "WALL")
                and group["sign"] > 0
                and group["decision"] == "CONFIRMED"
                and not group.get("protect")
                for group in groups
            ],
            np.asarray([len(part) for part in items], int),
        ).astype(bool)[hard]
        self.bulk = x[keep & bulk, :2]
        self.other = hits
        # Pending groups only protect the memory of an already confirmed surface
        # from being erased, never create a new obstacle.
        raw = x[:, :2]
        uncertain = a.get("range64", {}).get("EDGE_UNCERTAIN")
        if uncertain:
            # Preserve unknown evidence for clearing, never vote it as a wall.
            uncertain_xy = np.asarray(uncertain)*D @ rot(p[2]).T + p[:2]
            raw = np.vstack((raw,uncertain_xy))
        return p, hits, raw, reset, int(ok.sum())


class Map:
    def __init__(self):
        self.origin = None
        self.stamps = np.full((4, N, N), -np.inf)
        self.layers = self.stamps[:3]
        self.previous_floor = self.stamps[3]
        self.miss = np.zeros((N, N), np.uint8)
        self.bulk = np.zeros_like(self.miss)
        self.ring_votes = np.zeros_like(self.miss)
        self.released = np.full((N, N), -np.inf)
        self.removed = 0
        from boundary62 import Memory

        self.tip62 = Memory()
        self.ray64 = None

    def _window(self, t, write):
        """Page timestamp layers in/out of an epoch's fixed 5 cm tiles."""
        from terrain37 import MAX_AGE_S
        x, y = self.corner
        for a in range(x // N, (x + N - 1) // N + 1):
            for b in range(y // N, (y + N - 1) // N + 1):
                key = a, b
                if key not in self.tiles:
                    if not write:
                        continue
                    self.tiles[key] = (t, np.full_like(self.stamps, -np.inf))
                _, tile = self.tiles[key]
                i, j = a*N - x, b*N - y
                window = self.stamps[:, max(i, 0):min(i+N, N), max(j, 0):min(j+N, N)]
                patch = tile[:, max(-i, 0):min(N-i, N), max(-j, 0):min(N-j, N)]
                if write:
                    patch[:] = window
                    self.tiles[key] = (t, tile)
                else:
                    window[:] = patch
        if write:
            self.tiles = {k: v for k, v in self.tiles.items() if t-v[0] <= MAX_AGE_S}

    def update(
        self,
        p,
        t,
        hits,
        floor,
        candidates,
        reset=False,
        *,
        bulk=None,
        other=None,
        guard=None,
        occupied=None,
        observed_body=None,
        fringe62=None,
        consecutive62=True,
        review62=None,
        source62=None,
        ray_world=None,
    ):
        if reset:
            self.origin = None
        if self.origin is None:
            self.tip62.reset()
            self.ray64 = None
            self.R = rot(p[2])
            self.angle = p[2]
            self.origin = p[:2].copy()
            self.stamps.fill(-np.inf)
            self.tiles = {}
            self.corner = np.zeros(2, dtype=int)
            self.miss.fill(0)
            self.bulk.fill(0)
            self.ring_votes.fill(0)
            self.released.fill(-np.inf)
        shift = rounded((p[:2] - self.origin) @ self.R)
        self.origin += self.R @ (shift * D)
        if shift.any():
            self._window(t, True)
            self.corner += shift
            self.stamps.fill(-np.inf)
            self._window(t, False)
            for grid in [
                self.miss,
                self.bulk,
                self.ring_votes,
                self.released,
            ]:
                grid[:] = np.roll(grid, tuple(-shift), axis=(0, 1))
                for dim, k in enumerate(shift):
                    if k:
                        np.moveaxis(grid, dim, 0)[
                            slice(-k, None) if k > 0 else slice(0, -k)
                        ] = 0 if grid.dtype == np.uint8 else -np.inf

        def index(x):
            return rounded((x - self.origin) @ self.R) + M

        ground, wall, raw = self.layers
        ij = index(floor)
        bins = tuple(ij[inside(ij)].T)
        # All returns in one scan count as one observation per map cell.
        self.previous_floor[bins] = ground[bins]
        ground[bins] = t
        old = wall >= t - 12.0
        self.miss[~old] = 0
        self.bulk[~old] = 0
        scatter(wall, index(hits), t)
        scatter(self.released, index(hits), -np.inf)
        new = wall == t
        mask = np.zeros_like(self.bulk)
        if bulk is not None:
            scatter(mask, index(bulk), 1)
        if other is not None:
            scatter(mask, index(other), 0)
        # Mixed provenance, walls and depressions are never eligible.
        mask[old & (self.bulk == 0)] = 0
        self.bulk[new] = mask[new]
        scatter(raw, index(candidates), t)
        current = cv2.dilate(
            (raw == t).astype("uint8"), np.ones((3, 3), np.uint8)
        ).astype(bool)
        self.miss[current] = 0
        free = (ground == t) & ~current & np.isfinite(wall)
        self.miss[free] = np.minimum(self.miss[free] + 1, 4)
        direct = (self.miss >= 4) & old
        self.released[direct & (self.bulk > 0)] = t
        wall[direct] = -np.inf
        # Shadow-only: resolve sparse holes in the floor sampling pattern of a
        # disappearing confirmed bulk patch. Keep an audit trail separate from
        # direct clearance. A neighbour is never written into the floor layer.
        ones = np.ones((3, 3), np.uint8)
        blocked = current.astype(np.uint8)
        if guard is not None:
            scatter(blocked, index(guard), 1)
        around = (ground == t).astype(np.uint8)
        count = cv2.filter2D(around, -1, ones, borderType=cv2.BORDER_CONSTANT) - around
        # Support on opposing sides along at least two independent axes.
        sides = sum(
            cv2.erode(around, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            for k in PAIRS
        )
        blocked = cv2.dilate(blocked, ones)
        clear = (
            (blocked == 0)
            & (sides >= 2)
            & (count >= 4)
            & (self.bulk > 0)
            & old
            & ~direct
        )
        self.ring_votes[~clear] = 0
        self.ring_votes[clear] = np.minimum(self.ring_votes[clear] + 1, 4)
        neighbours = cv2.filter2D(
            (self.released >= t - 1.35).astype(np.uint8),
            -1,
            ones,
            borderType=cv2.BORDER_CONSTANT,
        )
        residual = (self.ring_votes >= 4) & (neighbours >= 2)
        wall[residual] = -np.inf
        self.cleared = np.argwhere((direct | residual) & old)
        self.inferred = np.argwhere(residual)
        if fringe62 is not None:
            self.tip62.update(
                self,
                shift,
                p,
                t,
                old,
                new,
                ground,
                wall,
                raw,
                hits,
                fringe62,
                guard,
                self.bulk,
                consecutive62,
                review62,
                source62,
            )
        if getattr(ray_world,"scan64",None) and self.ray64 is None:
            from ray64 import RayMemory
            self.ray64 = RayMemory()
        if self.ray64 is not None:
            veto = np.zeros_like(new)
            for protection in (guard,occupied):
                if protection is not None:
                    scatter(veto,index(protection),True)
            self.ray64.update(self,ray_world,p,t,index,old,new,wall,raw,hits,veto)
        occ = wall >= t - 12.0
        from terrain37 import MAX_AGE_S
        invalid = occ.astype(np.uint8)
        for warning in (guard, occupied):
            if warning is not None:
                scatter(invalid, index(warning), 1)
        if invalid.any():
            erase = cv2.dilate(invalid, ones).astype(bool)
            self.previous_floor[erase] = -np.inf
            ground[erase] = -np.inf
        history = self.previous_floor >= t - MAX_AGE_S
        known = distances(((ground == t) | history) & ~occ) <= 0.23
        scene = Scene(
            occ,
            known,
            wrap(p[2] - self.angle),
            self.origin - p[:2],
            self.R,
            bulk=self.bulk,
        )
        scene.history63 = scene.body_mask(history)
        if observed_body is None:
            observed_body = scene.body_mask(ground == t)
        scene.floor63 = scene.history63 | observed_body
        if fringe62 is not None:
            self.tip62.attach(scene, p, t, wall)
        return scene


class Scene:
    def __init__(self, occ, known, yaw=0.0, offset=None, R=None, rear=False, bulk=None):
        self.occ = occ.copy()
        self.known = known.copy()
        self.yaw = yaw
        self.R = R if R is not None else np.eye(2)
        self.offset = np.zeros(2) if offset is None else offset @ self.R
        self.rear = rear  # only set by simulator with explicit rear coverage
        self.bulk = np.zeros_like(self.occ) if bulk is None else (bulk > 0).copy()
        self.occ[[0, -1], :] = True
        self.occ[:, [0, -1]] = True
        self.dist = distances(self.occ)
        self.cost = 1.0 + np.maximum(0.0, 0.62 - self.dist) ** 2 * 9.0 + (~known) * 2.2
        self.hits = (np.argwhere(self.occ) - M) * D + self.offset
        self.unknown = (np.argwhere(~known) - M) * D + self.offset

    def cells(self, points):
        return rounded((points - self.offset)) + M

    def local(self, world, p):
        return (world - p[:2]) @ self.R

    def relative(self, pts):
        return np.asarray(pts) @ rot(self.yaw)

    def body_mask(self, mask):
        from path6 import MID, N as SIZE
        xy = self.relative((np.argwhere(mask) - M) * D + self.offset)
        cells = rounded(xy) + MID
        out = np.zeros((SIZE, SIZE), bool)
        out[tuple(cells[((cells >= 0) & (cells < SIZE)).all(axis=1)].T)] = True
        return out

    def bind_scan(self, world):
        self.observed63 = world.floor
        self.occupied63 = world.occupied
        self.warning63 = world.weak | world.down
        if not hasattr(self, "history63"):
            # Standalone simulator scenes have no odometric observations.
            self.history63 = np.zeros_like(self.observed63)
            self.floor63 = self.observed63 & ~(self.occupied63 | self.warning63)

    def boundary(self):
        edge = self.occ & ~cv2.erode(
            self.occ.astype("uint8"), np.ones((3, 3), np.uint8)
        ).astype(bool)
        edge[[0, -1], :] = False
        edge[:, [0, -1]] = False
        return (np.argwhere(edge) - M) * D + self.offset


class Target:
    def __init__(self):
        self.trail = deque(maxlen=96)
        self.key = None
        self.v = np.zeros(2)

    def update(self, r, p):
        key = r.get("task"), r.get("target_id")
        if self.key != key:
            self.__init__()
            self.key = key
        if (
            r.get("identity_check") not in ("DISTINCT", "SINGLE")
            or type(key[1]) is not int
            or key[1] <= 0
        ):
            return None
        if r.get("state") != "TRACK" or r.get("status") != "OK":
            return None
        if r.get("x_m") is None or r.get("y_m") is None:
            return None
        xy = p[:2] + rot(p[2]) @ np.array([r["x_m"], r["y_m"]])
        if not np.isfinite(xy).all():
            return None
        t = r["t_s"]
        if self.trail and (
            t - self.trail[-1][0] > 0.55
            or t <= self.trail[-1][0]
            or np.linalg.norm(self.trail[-1][1] - xy) > 0.8
        ):
            self.trail.clear()
            self.v[:] = 0
        self.trail.append((t, xy))
        slopes = [(xy - q) / (t - s) for s, q in self.trail if 0.24 <= t - s <= 0.85]
        if slopes:
            v = np.median(slopes, axis=0)
            self.v = 0.65 * self.v + 0.35 * v / max(1.0, np.linalg.norm(v) / 1.8)
        return xy, self.v.copy(), np.array([q for s, q in self.trail])
