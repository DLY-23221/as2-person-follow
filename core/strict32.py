"""Common 100 x 10 obstacle map. Does not create or send motion commands."""

import math
import ctypes
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from evidence19 import Streaks, CONFIRM_FRAMES
from path6 import N, MID, indices
from geometry42 import basis, surfaces42, bounds42, near_bounds64

MIN_POINTS = 100
if CONFIRM_FRAMES != 10:
    raise RuntimeError("R6.32 requires 10 consecutive scans")

DECIMATE_MM = 20.0
LINK_MM = 40.0
CANDIDATE_MM = LINK_MM + DECIMATE_MM * math.sqrt(3.0)
# Ground clutter below this relative height never forms a hard obstacle.
LOW_CLUTTER_MM = 60.0
# Cells inside the robot body region are self-returns, not obstacles.
BODY_I, BODY_J = 8, 4
# A BULK cell is hard only when enough lidar returns land in the 5 cm cell.
# Sparse fringe cells from a broad plane-fit-failed cloud are reflections or
# clutter and must not shrink the 0.42 m passage.
BULK_MIN_VOTES = 4


def _load_linkage():
    lib = Path(__file__).resolve().parent.parent / "build/linkage64.so"
    try:
        if lib.stat().st_mtime_ns <= Path(__file__).with_name("linkage64.cpp").stat().st_mtime_ns:
            return None
        entry = ctypes.CDLL(str(lib)).labels64
        array = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
        entry.argtypes = [ctypes.c_int, ctypes.c_int, array, array, array, array]
        entry.restype = ctypes.c_int
        return entry
    except (OSError, AttributeError):
        return None


_labels64 = _load_linkage()


def _integer_labels(points, keys, inverse, counts):
    if (_labels64 is None or points.dtype != np.int32 or len(points) < 100
            or len(points) > 100000 or len(keys) > 11000 or points.shape[1] < 3
            or DECIMATE_MM != 20 or LINK_MM != 40 or keys.min() < -2048 or keys.max() > 2048):
        return None
    ordered = np.ascontiguousarray(points[np.argsort(inverse, kind="stable"), :3])
    labels = np.empty(len(keys), np.int32)
    if _labels64(len(keys), len(points), np.ascontiguousarray(keys, np.int32),
                 ordered, counts.cumsum(dtype=np.int32), labels):
        return labels
    return None


def pair_components(size, pairs):
    """Hook roots along real edges and compress chains without sorting a CSR."""
    root = np.arange(size, dtype=np.int32)
    left, right = pairs.astype(np.int32, copy=False).T
    for _ in range(6):
        if not len(left):
            # Same component order as csgraph: smallest input index first.
            heads = root == np.arange(size)
            ids = heads.cumsum(dtype=np.int32) - 1
            return int(heads.sum()), ids[root]
        np.minimum.at(root, np.maximum(left, right), np.minimum(left, right))
        while True:
            parent = root[root]
            if np.array_equal(root, parent):
                break
            root = parent
        left, right = root[left], root[right]
        different = left != right
        left, right = left[different], right[different]
    # Bound the number of edge passes even for adversarial chain ordering.
    graph = csr_matrix((np.ones(len(pairs), bool), pairs.T), shape=(size, size))
    return connected_components(graph, directed=False)


def voxel_labels(xyz, keys, first, inverse, counts):
    """A voxel's diagonal is below 40 mm. Join voxels only by actual sample pairs."""
    size = len(first)
    if size > 0.65 * len(xyz) and 125 * int(counts @ counts) < 4000000:
        pairs = cKDTree(xyz, balanced_tree=False, compact_nodes=False).query_pairs(
            LINK_MM, output_type="ndarray")
        return pair_components(len(xyz), pairs)[1][first]
    representatives = xyz[first]
    pairs = cKDTree(representatives, balanced_tree=False, compact_nodes=False).query_pairs(
        LINK_MM, output_type="ndarray")
    components, labels = pair_components(size, pairs)
    if components == 1 or size == len(xyz):
        return labels
    tree = cKDTree(keys * DECIMATE_MM, balanced_tree=False, compact_nodes=False)
    # Distinct integer voxels. A candidate can differ by at most 3 indices
    # per axis, including itself. Skip the full tree traversal when even
    # the enclosing cube cannot reach the existing density budget.
    cube = (2 * math.floor(CANDIDATE_MM / DECIMATE_MM) + 1) ** 3
    if size * cube > 4000000 and tree.count_neighbors(tree, CANDIDATE_MM) > 4000000:
        raise ValueError("SCAN_TOO_DENSE_FOR_ANALYSIS")
    left, right = tree.query_pairs(CANDIDATE_MM, output_type="ndarray").T
    unresolved = (labels[left] != labels[right]) & ((counts[left] > 1) | (counts[right] > 1))
    left, right = left[unresolved], right[unresolved]
    if not len(left):
        return labels
    order = np.argsort(inverse, kind="stable")
    ordered = xyz[order]
    stops = counts.cumsum()
    starts = stops - counts
    low = np.minimum.reduceat(ordered, starts, axis=0)
    high = np.maximum.reduceat(ordered, starts, axis=0)
    lower = np.maximum(0, np.maximum(low[left] - high[right], low[right] - high[left]))
    possible = np.einsum("ij,ij->i", lower, lower) <= LINK_MM ** 2
    edges = set()
    for first_id, other_id in zip(left[possible], right[possible]):
        edge = (labels[first_id], labels[other_id])
        if edge in edges:
            continue
        first_set = ordered[starts[first_id]:stops[first_id]]
        other_set = ordered[starts[other_id]:stops[other_id]]
        if len(first_set) * len(other_set) > 1024:
            linked = cKDTree(first_set).query(other_set)[0].min() <= LINK_MM
        else:
            delta = first_set[:, None] - other_set
            linked = np.einsum("ijk,ijk->ij", delta, delta).min() <= LINK_MM ** 2
        if linked:
            edges.add(edge)
    if not edges:
        return labels
    graph = csr_matrix((np.ones(len(edges), bool), np.asarray(list(edges)).T),
                       shape=(components, components))
    return connected_components(graph, directed=False)[1][labels]


def unique_xyz(xyz):
    """Same lexicographic order and first index as unique(axis=0) for mm triples."""
    if (xyz.dtype.kind in "iu" and len(xyz)
            and xyz.min() >= -32768 and xyz.max() <= 32767):
        x, y, z = xyz.astype(np.int64, copy=False).T
        # Each signed digit spans less than the radix. The mapping is
        # injective, ordered and fits in 49 bits even for negative values.
        packed = ((x * 65536) + y) * 65536 + z
        return np.unique(packed, return_index=True, return_inverse=True, return_counts=True)[1:]
    return np.unique(xyz, axis=0, return_index=True, return_inverse=True, return_counts=True)[1:]


def components32(points, *, summary=None):
    """Return exact 40 mm components of the distinct original measurements."""
    if not len(points):
        return
    take, _, _ = unique_xyz(points[:, :3])
    points = points[take]
    xyz = np.asarray(points[:, :3], dtype=np.float64)
    key = np.floor(xyz / DECIMATE_MM).astype(np.int64)
    first, inverse, counts = unique_xyz(key)
    keys = key[first]
    inverse = inverse.reshape(-1)
    rep_label = _integer_labels(points, keys, inverse, counts)
    if rep_label is None:
        rep_label = voxel_labels(xyz, keys, first, inverse, counts)
    elif len(keys) > .65 * len(points) and 125 * int(counts @ counts) < 4000000:
        # The sparse SciPy branch orders components by first point.
        by_point = rep_label[inverse]
        locations = np.full(int(by_point.max())+1, len(points))
        np.minimum.at(locations, by_point, np.arange(len(points)))
        rep_label = np.argsort(np.argsort(locations))[rep_label]
    label = rep_label[inverse]
    sizes = np.bincount(label)
    if summary is not None:
        # Only top-level subthreshold groups are count-only. Residual branches
        # still need their measured coordinates for fragment diagnostics.
        summary["max_points"] = max(summary["max_points"], int(sizes.max()))
        summary["groups_below_100"] += int(np.count_nonzero((sizes > 0) & (sizes < MIN_POINTS)))
    order = np.argsort(label, kind="stable")
    ends = sizes.cumsum()
    for k in np.flatnonzero(sizes >= (1 if summary is None else MIN_POINTS)):
        yield points[order[ends[k] - sizes[k] : ends[k]]]




def pole42(g):
    """Classify a compact, vertically-extended return column as a hard POLE.

    Plane-fit only finds flat vertical walls. Round pillars, table legs and
    door posts fail the planar test and previously merged into one broad BULK
    cloud that blocked the whole corridor. A POLE is a real obstacle only when
    it is compact on the ground plane and tall enough to matter: scattered
    floor clutter (wires, carpet, reflections) is neither.
    """
    if len(g) < MIN_POINTS:
        return False
    rise = float(np.ptp(g[:, 3]))
    span_x = float(np.ptp(g[:, 0]))
    span_y = float(np.ptp(g[:, 1]))
    return rise >= 300.0 and max(span_x, span_y) <= 350.0


def _unmodeled(by_kind, group):
    high = group[group[:, 3] >= LOW_CLUTTER_MM]
    if len(high) < MIN_POINTS:
        by_kind["CLUTTER"].append((group, None))
    else:
        by_kind["POLE" if pole42(high) else "BULK"].append((high, None))


class PatchHistory:
    """Prior 5 cm cells in the current body frame, independent of group labels."""

    def __init__(self):
        self.previous = None
        self.scans = []

    def begin(self, seq, stamp, twist):
        if self.previous is not None:
            last, time0, velocity = self.previous
            elapsed = stamp - time0
            if seq != last + 1 or not 0.04 <= elapsed <= 0.165:
                self.scans.clear()
            else:
                forward, lateral, yaw = (velocity + np.asarray(twist)) * 0.5
                angle = yaw * elapsed
                cosine, sine = math.cos(angle), math.sin(angle)
                rotation = np.array([[cosine, -sine], [sine, cosine]])
                half = angle * 0.5
                shift = 1000 * elapsed * np.sinc(half / np.pi) * np.array([
                    forward * math.cos(half) - lateral * math.sin(half),
                    lateral * math.cos(half) + forward * math.sin(half)])
                self.scans = [(cells - shift) @ rotation for cells in self.scans[-3:]]
        self.previous = seq, stamp, np.array(twist, float)
        self.trees = None
        self.current = []

    def observe(self, cells):
        nearby = (cells[:, 0] >= -4) & (cells[:, 0] <= 40) & (abs(cells[:, 1]) <= 22)
        self.current.append(cells[nearby] * 50.0)

    def finish(self):
        self.scans.append(np.vstack(self.current) if self.current else np.empty((0, 2)))

    def fringe(self, cells, inverse, points, promoted):
        rejected = np.zeros(len(cells), bool)
        if len(self.scans) < 3 or len(points) < 2 * MIN_POINTS:
            return rejected
        votes = np.bincount(inverse, minlength=len(cells))
        sparse = (promoted & (votes <= 10) & (cells[:, 0] > 0)
                  & (cells[:, 0] <= 32) & (abs(cells[:, 1]) <= 14))
        if not sparse.any() or votes[promoted & (votes > 10)].sum() < MIN_POINTS:
            return rejected
        low = np.full(len(cells), np.inf)
        high = -low
        np.minimum.at(low, inverse, points[:, 3])
        np.maximum.at(high, inverse, points[:, 3])
        candidates = np.flatnonzero(sparse & (high - low < 60))
        if not len(candidates):
            return rejected
        if self.trees is None:
            self.trees = [cKDTree(scan) for scan in self.scans]
        positions = cells[candidates] * 50.0
        support = sum(np.isfinite(tree.query(positions, distance_upper_bound=40.0)[0])
                      for tree in self.trees)
        rejected[candidates[support < 2]] = True
        if votes[rejected].sum() >= min(100, 0.05 * len(points)):
            rejected.fill(False)
        return rejected


class Strict32:
    native64 = _labels64 is not None

    def __init__(self, *, filter_body=False, corner_review=False):
        self.corner_review = corner_review
        self.filter_body = filter_body
        self.reset()

    def reset(self):
        self.tracks = {key: Streaks() for key in ("BULK", "WALL", "POLE", "BRANCH", "DROP", "CLUTTER")}
        self.tracks["EDGE"] = Streaks()
        self.views64 = None
        self.ns = None
        self.patches = PatchHistory()

    def scan(self, points, seq, t, ns, twist, plane=None, *, rays=None, pose=None):
        """Each row = x,y,z,relative height (mm), sign (+1 or -1)."""
        p = np.asarray(points)
        if (
            p.ndim != 2
            or p.shape[1] != 5
            or not np.isfinite(p).all()
            or not np.isfinite([t, *twist]).all()
            or not np.isin(p[:, 4], [-1, 1]).all()
            or not isinstance(ns, int)
            or ns <= 0
        ):
            self.reset()
            raise ValueError("INVALID_SCAN32")
        if self.ns is not None and ns <= self.ns:
            self.reset()
            self.ns = ns
            raise ValueError("REPEATED_OR_REVERSED_SCAN32")
        if self.ns is not None and not 40000000 <= ns - self.ns <= 165000000:
            self.reset()
        self.ns = ns
        self.patches.begin(seq, t, twist)
        up = np.zeros((N, N), bool)
        down = np.zeros_like(up)
        note = dict(
            status="OK",
            min_points=MIN_POINTS,
            threshold=CONFIRM_FRAMES,
            max_points=0,
            groups_below_100=0,
            clusters=[],
            confirmed=[],
            pending=[],
            immediate=[],
            changed=[],
            reasons={},
        )
        stat = note["geometry42"] = dict(
            planes=[], corners=0, small_branches=0, small_points=0, max_small=0, fragments=[], branch_groups=0
        )
        stat["method63"] = "HOUGH_TLS"
        main = p
        if self.corner_review:
            from corner63 import review
            from range64 import segment, EdgeViews
            if rays is not None and pose is not None:
                if self.views64 is None:
                    self.views64 = EdgeViews()
                edge, stats = segment(p,rays,history=(self.views64,seq,t,pose))
            else:
                self.views64 = None
                edge, stats = segment(p,rays)
            if rays is not None:
                p = np.column_stack((p,np.arange(len(p),dtype=np.int32)))
            main = p[~edge]
            edge_points = p[edge]
            note["range64"] = stats
            stat["review63"] = dict(outside=0, paired=stats.get("paired",0))
        pairs = []
        frame = basis(plane)
        by_kind = {k: [] for k in self.tracks}
        for sign in (1, -1):
            for g in components32(main[main[:, 4] == sign], summary=note):
                faces, residual = surfaces42(g, frame, review=self.corner_review) if sign == 1 else ([], g)
                if self.corner_review and len(faces) == 2:
                    faces, residual, record = review(faces, residual, frame)
                    for key, value in record.items():
                        stat["review63"][key] += value
                if not faces:
                    if sign < 0:
                        by_kind["DROP"].append((g, None))
                        continue
                    _unmodeled(by_kind, g)
                    continue
                ref = len(stat["planes"])
                if len(faces) == 2:
                    pairs.append((ref, ref+1))
                    stat["corners"] += 1
                if faces[0][1].get("vertical_retry63"):
                    stat["corner_retry63"] = stat.get("corner_retry63", 0) + 1
                for wall, model in faces:
                    by_kind["WALL"].append((wall, len(stat["planes"])))
                    stat["planes"].append(model)
                cut = faces[0][1].get("layer_cut_mm63")
                if cut is not None:
                    stat["layer_corners63"] = stat.get("layer_corners63", 0) + 1
                    # A few bridging returns must not turn an independent
                    # object into a wall branch and reset its confirmation.
                    same = (residual[:,3] < cut) == (faces[0][1]["layer_side63"] == "LOWER")
                    fragments = []
                    for other in components32(residual[~same]):
                        if len(other) >= MIN_POINTS:
                            _unmodeled(by_kind, other)
                        else:
                            fragments.append(other)
                    residual = np.concatenate([residual[same], *fragments])
                # Rebuild connectivity without any wall point. No branch can
                # borrow wall support or its history, even if it touches it.
                for branch in components32(residual):
                    if len(branch) < MIN_POINTS:
                        note["groups_below_100"] += 1
                        stat["small_branches"] += 1
                        stat["small_points"] += len(branch)
                        stat["max_small"] = max(len(branch), stat["max_small"])
                        if len(branch) >= 3:
                            xyz = branch[:, [0, 1, 3]]
                            stat["fragments"].append(
                                dict(
                                    plane=ref,
                                    points=len(branch),
                                    min_xyh_mm=xyz.min(axis=0).tolist(),
                                    max_xyh_mm=xyz.max(axis=0).tolist(),
                                )
                            )
                        continue
                    by_kind["BRANCH"].append((branch, ref))
                    stat["branch_groups"] += 1
        if self.corner_review:
            # A detached patch has its own connected components and streaks.
            # Do not let it inherit or renew another group's confirmation.
            if len(edge_points):
                from range64 import edge_groups
                for part in edge_groups(edge_points, rays, MIN_POINTS):
                    by_kind["EDGE"].append((part, None))
            self.edge_points64 = edge_points[:,:5]
            self.edge_mask64 = edge
            stats["edge_points"] = len(edge_points)
            stats["edge_groups"] = len(by_kind["EDGE"])
            if len(edge_points):
                xy = np.column_stack(indices(edge_points[:,0]/1000.,edge_points[:,1]/1000.))
                key = np.unique(xy[:,0]*N+xy[:,1])
                stats["edge_cells"] = (np.column_stack((key//N,key%N))-MID).tolist()
        stat["fragments"] = sorted(stat["fragments"], key=lambda g: -g["points"])[:16]
        for kind, tracker in self.tracks.items():
            sign = -1 if kind == "DROP" else 1
            mask = down if sign < 0 else up
            groups = by_kind[kind]
            centres = [np.median(g[:, [0, 1, 3]], axis=0) for g, _ in groups]
            # Update empty tracks as well. A missed scan cancels a streak.
            keys = centres
            if kind == "WALL":
                keys = []
                for centre, (_, ref) in zip(centres, groups):
                    key = centre.copy()
                    key[:2] = stat["planes"][ref].get("anchor_xy_mm63", centre[:2])
                    keys.append(key)
            counts = tracker.update(keys, seq, t, twist)
            for (g, ref), centre, count in zip(groups, centres, counts):
                raw_ij = np.column_stack(indices(g[:, 0] / 1000.0, g[:, 1] / 1000.0))
                if raw_ij.min() < 0 or raw_ij.max() >= N:
                    self.reset()
                    raise ValueError("OUTSIDE_GRID32")
                code, inv = np.unique(raw_ij[:, 0] * N + raw_ij[:, 1], return_inverse=True)
                ij = np.column_stack((code // N, code % N))
                body = (abs(ij[:, 0] - MID) <= BODY_I) & (abs(ij[:, 1] - MID) <= BODY_J)
                ok = len(g) >= MIN_POINTS and count >= CONFIRM_FRAMES
                local = ij - MID
                promote = np.ones(len(ij), bool)
                if kind == "BULK":
                    # Self-returns inside the body region and sparse fringe cells
                    # from a broad plane-fit-failed cloud are never obstacles.
                    # They otherwise merge into one cloud and stop the robot while
                    # the real obstacle is still a safe distance away.
                    votes = np.bincount(inv.ravel(), minlength=len(ij))
                    solid = votes >= BULK_MIN_VOTES
                    promote = ~body & solid if self.filter_body else solid
                if kind in ("WALL", "POLE", "BRANCH", "BULK"):
                    # In review mode a subthreshold BULK cell cannot vouch
                    # for a later protrusion. Count before the temporal test
                    # so a genuine new tip can still establish a history.
                    self.patches.observe(local[promote] if self.corner_review else local)
                fringe = []
                if ok and kind in ("BULK", "BRANCH"):
                    isolated = self.patches.fringe(local, inv.ravel(), g, promote)
                    promote &= ~isolated
                    fringe = local[isolated].tolist()
                cells = local[promote].tolist()
                ij_hard = ij[promote]
                soft_cells = local[~promote].tolist()
                row = dict(
                    points=len(g),
                    count=count,
                    sign=sign,
                    centre_mm=centre.tolist(),
                    cells=cells,
                    protect=None,
                    kind42=kind,
                    plane42=ref,
                    decision="CONFIRMED" if ok else "PENDING",
                )
                if kind in ("BRANCH", "BULK", "EDGE"):
                    # The centre of a large component is not the height of its
                    # protruding edge. Match only heights observed in each cell.
                    bins = inv.ravel()
                    height = np.bincount(bins, weights=g[:, 3]) / np.bincount(bins)
                    row["cell_height_mm63"] = np.rint(height[promote]).astype(int).tolist()
                # Diagnostic only. Never make a small cell an independent obstacle.
                if ok and body.any():
                    votes = np.bincount(inv.ravel(), minlength=len(ij))
                    row["body_votes48"] = [
                        [int(x), int(y), int(n)]
                        for (x, y), n in zip(ij[body] - MID, votes[body])
                    ]
                if soft_cells:
                    row["soft_cells"] = soft_cells
                if fringe:
                    row["fringe63"] = fringe
                if ok and self.corner_review and kind in ("BRANCH","BULK"):
                    fine = near_bounds64(g,local,inv.ravel(),promote)
                    if fine:
                        row["near_bounds64"] = fine
                if ok and kind == "WALL":
                    row["bounds42"] = bounds42(
                        g, ij - MID, inv.reshape(-1), stat["planes"][ref]["normal_xyz"]
                    )
                if kind == "CLUTTER":
                    row["soft"] = True
                note["clusters"].append(row)
                if ok and kind != "CLUTTER":
                    mask[tuple(ij_hard.T)] = True
                else:
                    note["pending"].extend([i, j, count] for i, j in cells)
        confirmed_walls = {r["plane42"] for r in note["clusters"]
                           if r["kind42"] == "WALL" and r["decision"] == "CONFIRMED"}
        stat["confirmed_corners63"] = sum(i in confirmed_walls and j in confirmed_walls
                                           for i,j in pairs)
        self.patches.finish()
        occupied = up | down
        note["confirmed"] = (np.argwhere(occupied) - MID).tolist()
        if self.corner_review:
            hard = set(map(tuple, note["confirmed"]))
            stats["EDGE_UNCERTAIN"] = [c for c in stats.get("edge_cells", ()) if tuple(c) not in hard]
        note["bulk"] = [
            list(k)
            for c in note["clusters"]
            if c["decision"] == "CONFIRMED"
            for k in (c.get("cells") if c.get("soft") else c.get("soft_cells", []))
        ]
        # Verify the actual grid against the qualifying group records.
        allowed = {
            tuple(k)
            for c in note["clusters"]
            if c["points"] >= 100 and c["count"] >= 10 and not c.get("soft")
            for k in c["cells"]
        }
        if set(map(tuple, note["confirmed"])) != allowed:
            self.reset()
            raise ValueError("GRID_INVARIANT32")
        return occupied, down, note

    def observe(self, world, points, seq, t, ns):
        occ, down, note = self.scan(points, seq, t, ns, world.twist, world.diag.get("plane"),
                                   rays=getattr(world, "scan64", None),
                                   pose=world.diag.get("odom30") if world.diag.get("registered") else None)
        if self.corner_review:
            world.edge_points64 = self.edge_points64
            world.edge_mask64 = self.edge_mask64
            world.points64 = points
        world.occupied = occ
        world.down = down
        world.weak = np.zeros_like(occ)
        world.bulk = np.zeros_like(occ)
        for i, j in note.get("bulk", []):
            world.bulk[MID + i, MID + j] = True
        world.diag["evidence19"] = note
        world.diag["strict32"] = True
        return world
