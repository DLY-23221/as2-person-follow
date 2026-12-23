"""Bounded SE(2) lattice. XY grid axes are fixed within an odometry epoch."""

import heapq, math
import cv2
import numpy as np
from grid50 import A, B, L, D, M, N, wrap, rot, inside, distances, scatter

H = 16
DIR = [
    tuple(np.rint(rot(k * A)[:, 0] * (2 if k % 2 else 1)).astype(int).tolist())
    for k in range(H)
]


def kernel(k, turn=False):
    # Envelope of the box at 11 orientations, including the space between samples.
    pts = np.moveaxis(np.mgrid[-12:13, -12:13], 0, -1) * D
    occ = np.zeros(pts.shape[:2], bool)
    for a in np.linspace(k * A, k * A + (A if turn else 0), 11 if turn else 1):
        v = np.abs(pts @ rot(a))
        margin = D * 0.5 * (abs(math.sin(a)) + abs(math.cos(a))) + .009
        occ |= (v[..., 0] <= L + margin) & (v[..., 1] <= B + margin)
    return occ.astype("uint8")


K = [kernel(k) for k in range(8)]
T = [kernel(k, True) for k in range(8)]


def cspace(s):
    occ = s.occ.astype("uint8")
    return [cv2.dilate(occ, k).astype(bool) for k in K + T]


def sight(s, pt, goal):
    n = max(2, int(math.ceil(np.linalg.norm(pt - goal) / 0.025)))
    idx = s.cells(np.linspace(pt, goal, n, endpoint=False))
    return inside(idx).all() and not s.occ[tuple(idx.T)].any()


def target_visible(s, pt, person):
    # The last return can be the observed torso itself. Shorten the optical
    # ray only; occupancy and the full swept robot test remain unchanged.
    v = person - pt
    return sight(s, pt, person - v * min(0.25 / max(1e-6, np.linalg.norm(v)), 1.0))


def guidance(s, person, v, history, gap):
    # Follow the person where they are now, not where they are predicted to be.
    # Steering toward ``person + 0.36 * v`` lets a fast-moving target pull the
    # standoff point ahead of itself, so the robot chases the trail instead of
    # the person. The radial speed feedforward in Local.decide still matches a
    # moving target without moving the goal.
    norm = max(1e-5, np.linalg.norm(person))
    direction = person / norm
    goal = person - direction * gap
    if np.linalg.norm(goal) > 2.95:
        goal *= 2.95 / np.linalg.norm(goal)
    # Do not add the historical trail to the path cost. Ground that a person
    # walked over earlier is not evidence that it is still clear for the robot,
    # and preferring it biases the route toward the trail rather than the person.
    return goal, s.cost.copy()


def potential(s, cost, person, goal, standoff, partial):
    # Relax orientation and solve a 2-D cost-to-go field to guide the full search around walls.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    x = np.arange(N * N, dtype=np.int32).reshape((N, N))
    free = s.dist > B
    left = []
    right = []
    w = []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        nxt = np.roll(x, (-di, -dj), (0, 1))
        ok = free & free.ravel()[nxt]
        i = x[ok]
        j = nxt[ok]
        left.append(i)
        right.append(j)
        w.append(0.5 * D * math.hypot(di, dj) * (cost.ravel()[i] + cost.ravel()[j]))
    X = (np.arange(N) - M) * D + s.offset[0]
    Y = (np.arange(N) - M) * D + s.offset[1]
    d = np.hypot(X[:, None] - person[0], Y - person[1])
    r = np.hypot(X[:, None] - goal[0], Y - goal[1])
    valid = (
        (r < 0.15)
        if partial
        else ((d >= standoff) & (d <= standoff + 0.19) & (r < 1.18))
    )
    # Approach from the goal side of a wall by propagating from the target over free space.
    sel = valid & free & (s.dist > 0.32)
    if not sel.any():
        sel = valid & free
    if not sel.any():
        return None
    left.append(x[sel])
    right.append(np.full(sel.sum(), N * N))
    w.append(0.65 * r[sel] + 0.85 * np.maximum(0, d[sel] - standoff))
    graph = csr_matrix(
        (np.concatenate(w), (np.concatenate(left), np.concatenate(right))),
        shape=(N * N + 1, N * N + 1),
    )
    return dijkstra(graph, directed=False, indices=N * N)[:-1].reshape(N, N)


def search(s, person, goal, standoff, cost, blocked, reverse=False, budget=6200):
    """Only initial straight backing is available and it is bounded. After that, replan."""
    ox, oy = s.offset
    start = (M, M, round(s.yaw / A) % H)
    if blocked[start[2] % 8][M, M]:
        return [], "OVERLAP", 0
    gx, gy = goal
    px, py = person
    partial = np.linalg.norm(goal - person) > standoff + 0.35
    if np.linalg.norm(person) > 3.6:
        partial = True
    queue = [(0.0, 0.0, start)]
    dist = {start: 0.0}
    prev = {start: None}
    visited = 0
    best = None
    score = float("inf")
    if reverse and s.rear:
        i, j, h = start
        dx, dy = DIR[h]
        for b in range(1, 6):
            i -= dx
            j -= dy
            if (
                math.hypot(i - M, j - M) * D > getattr(s, "trail_limit58", 0.251) + 1e-8
                or blocked[h % 8][i, j]
                or (
                    not s.known[i, j]
                    and not (
                        getattr(s, "trail58", False)
                        and math.hypot(i - M, j - M) * D <= 0.20
                    )
                )
            ):
                break
            node = (i, j, h)
            prev[node] = (i + dx, j + dy, h)
            dist[node] = 0.5 + 2.0 * b * D
            heapq.heappush(queue, (dist[node], dist[node], node))
    guided = None
    if (
        not s.known.all()
        or not sight(s, np.zeros(2), goal)
        or reverse
        or np.min(s.dist[tuple(s.cells(np.linspace([0.0, 0.0], goal, 36)).T)]) < 0.42
    ):
        guided = potential(s, cost, person, goal, standoff, partial)
        if guided is None or not math.isfinite(guided[M, M]):
            return [], "DISCONNECTED", 0
    while queue and visited < budget:
        f, g, node = heapq.heappop(queue)
        if g > dist[node]:
            continue
        if best and f > score + 0.08:
            break
        i, j, h = node
        visited += 1
        x = (i - M) * D + ox
        y = (j - M) * D + oy
        goal_dist = math.hypot(gx - x, gy - y)
        target_dist = math.hypot(px - x, py - y)
        if (partial and goal_dist < 0.15) or (
            not partial
            and standoff <= target_dist <= standoff + 0.19
            and goal_dist < 1.18
        ):
            delta = abs(wrap(math.atan2(py - y, px - x) - h * A))
            value = (
                g
                + 0.65 * goal_dist
                + 0.36 * delta
                + (0.0 if partial else 0.85 * (target_dist - standoff))
            )
            if (
                delta <= 0.63
                and value < score
                and (partial or target_visible(s, np.array([x, y]), person))
            ):
                best = node
                score = value
        dx, dy = DIR[h]
        for turn in (0, -1, 1):
            if not turn:
                ni = i + dx
                nj = j + dy
                nh = h
                danger = blocked[h % 8]
                if danger[ni, nj]:
                    continue
                if (
                    dx
                    and dy
                    and (
                        danger[ni - dx // abs(dx), nj] or danger[ni, nj - dy // abs(dy)]
                    )
                ):
                    continue
                step = D * math.hypot(dx, dy) * float(cost[ni, nj])
            else:
                ni, nj = i, j
                nh = (h + turn) % H
                if blocked[8 + (h + (turn < 0) * -1) % 8][i, j]:
                    continue
                step = 0.087 + 0.025 * (cost[i, j] - 1.0)
            v = (ni, nj, nh)
            nd = g + step
            if nd >= dist.get(v, 1e8):
                continue
            rx = gx - (ni - M) * D - ox
            ry = gy - (nj - M) * D - oy
            heuristic = 1.28 * math.hypot(rx, ry) + 0.16 * abs(
                wrap(math.atan2(ry, rx) - nh * A)
            )
            if guided is not None:
                heuristic = 1.7 * guided[ni, nj] + 0.09 * abs(
                    wrap(math.atan2(ry, rx) - nh * A)
                )
            dist[v] = nd
            prev[v] = node
            heapq.heappush(queue, (nd + heuristic, nd, v))
    if best is None:
        return [], "BUDGET" if queue else "NO_ROUTE", visited
    path = []
    while best is not None:
        i, j, k = best
        path.append([(i - M) * D + ox, (j - M) * D + oy, wrap(k * A)])
        best = prev[best]
    path.reverse()
    # A rotation at the start cell must pivot about the measured origin,
    # not translate to the rounded grid centre on its first step.
    for node in path:
        if node[0] != ox or node[1] != oy:
            break
        node[:2] = [0.,0.]
    path[0] = [0.0, 0.0, s.yaw]
    return np.array(path), "FRONTIER" if partial else "FOUND", visited


def corridor56(s, poses):
    """Conservative centred width along dense SE(2) poses, capped at 1 m.
    Test occupied squares, not just their centres. Bound inter-sample corner
    displacement by the same 9 mm used by sweep() for the 42 cm envelope.
    For wider hypothetical bodies increase the rotational allowance too.
    """
    if not len(poses) or not np.isfinite(poses).all():
        return 0.0
    xy, a = poses[:, :2], poses[:, 2]
    c, sn = np.cos(a)[:, None], np.sin(a)[:, None]
    step = np.diff(xy, axis=0)
    da = np.abs(np.diff(np.unwrap(a)))
    travel = np.hypot(step[:, 0], step[:, 1])

    def fits_margin(half):
        return max(
            0.009, float(np.max((travel + np.hypot(L, half) * da) * 0.5, initial=0))
        )

    pad = 0.5 * D * (abs(c) + abs(sn))
    hits = s.hits
    hits = hits[((hits >= xy.min(0) - 0.75) & (hits <= xy.max(0) + 0.75)).all(1)]
    narrow, wide = 0.5, 0.5
    for i in range(0, len(hits), 128):
        x, y = hits[i : i + 128].T
        dx = x - xy[:, 0, None]
        dy = y - xy[:, 1, None]
        f = abs(c * dx + sn * dy) - pad
        lat = abs(-sn * dx + c * dy) - pad
        for j, half in enumerate((B, 0.5)):
            margin = fits_margin(half)
            limit = float(np.min(lat, where=f <= L + margin, initial=1.0)) - margin
            if j:
                wide = min(wide, limit)
            else:
                narrow = min(narrow, limit)
    if narrow < B - 1e-10:
        return max(0.0, math.floor(2 * narrow * 10000) / 10000)
    return max(2 * B, math.floor(2 * wide * 10000) / 10000)


def sweep(s, poses, ground=False, *, rear_ground=None):
    """Continuous box/cell test sampled with half-step padding. Check newly swept ground."""
    xy = poses[:, :2]
    a = poses[:, 2]
    c = np.cos(a)[:, None]
    sn = np.sin(a)[:, None]
    pad = 0.5 * D * (abs(c) + abs(sn)) + 0.009
    bound = np.max(abs(xy), axis=0) + 0.52
    for idx, points in enumerate((s.hits, s.unknown) if ground else (s.hits,)):
        p = points[(abs(points[:, 0]) < bound[0]) & (abs(points[:, 1]) < bound[1])]
        if idx:
            if not np.any(xy):
                # Pure rotation stays on the ground the robot is already standing
                # on and needs no new floor support. Obstacles are still checked
                # on the preceding hits pass. Unmapped floor beside/behind the
                # body must not veto an in-place turn.
                continue
            if (
                getattr(s, "trail58", False)
                and len(poses)
                and np.max(abs(a - s.yaw)) < 1e-8
            ):
                local = s.relative(xy)
                if (
                    (abs(local[:, 1]) < 1e-7).all()
                    and local[:, 0].min() >= -0.221
                    and local[:, 0].max() <= 1e-7
                    and local[:, 0].min() < 0
                ):
                    tail = s.relative(p)
                    p = p[
                        ~(
                            (tail[:, 0] >= -0.65)
                            & (tail[:, 0] <= -0.4)
                            & (abs(tail[:, 1]) <= 0.25)
                        )
                    ]
            q = (p - poses[0, :2]) @ rot(poses[0, 2])
            if rear_ground is None:
                step = xy[-1] - xy[0]
                rear_ground = step @ rot(a[0])[:, 0] < 0
            outside = (abs(q[:, 0]) > L + 0.01) | (abs(q[:, 1]) > B + 0.01)
            p = p[outside & ((q[:, 0] < -L) if rear_ground else (q[:, 0] > 0))]
        if not len(p):
            continue
        for start in range(0, len(p), 128):
            part = p[start : start + 128]
            x = part[:, 0] - xy[:, 0, None]
            y = part[:, 1] - xy[:, 1, None]
            extra = 0.0 if idx else pad
            if (
                (abs(c * x + sn * y) <= L + extra) & (abs(-sn * x + c * y) <= B + extra)
            ).any():
                return "UNKNOWN_GROUND" if idx else "COLLISION"
    return "CLEAR"


def dense(path):
    blocks = []
    for a, b in zip(path, path[1:]):
        delta = b - a
        delta[2] = wrap(delta[2])
        n = max(1, math.ceil((math.hypot(*delta[:2]) + 0.46 * abs(delta[2])) / 0.017))
        blocks.append(a + np.arange(n)[:, None] / n * delta)
    return np.vstack(blocks + [path[-1:]])


def delayed_entry(s, path):
    """Try finishing the last part of a multi-step pivot during translation."""
    moving = np.flatnonzero(np.any(path[:, :2] != 0., axis=1))
    if not len(moving) or moving[0] < 3:
        return None
    # Leave the first primitive unchanged. Only accept a full rechecked path.
    i = moving[0] - 1
    candidate = path.copy()
    candidate[i, 2] += .5 * wrap(path[i-1, 2] - path[i, 2])
    if sweep(s, dense(candidate)) == "CLEAR":
        return candidate
    return None


def smooth(s, path):
    # Subdivide corners in pose space only if the complete rounded footprint fits.
    if len(path) < 3:
        return path
    p = path.copy()
    p[:, 2] = np.unwrap(p[:, 2])
    for _ in range(3):
        q = p.copy()
        q[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
        if sweep(s, dense(q)) != "CLEAR":
            break
        p = q
    return p


def early56(s, path, person):
    """Replace late steering by an earlier tangent only if the entire manoeuvre
    including entry and exit rotations fits. No change for unobstructed routes.
    """
    if len(path) < 4:
        return path
    axis = person / np.linalg.norm(person)
    # Preserve the chosen side and endpoint. Try the path's greatest offset.
    deviation = path[:, :2] @ np.array([-axis[1], axis[0]])
    i = int(np.argmax(abs(deviation)))
    if abs(deviation[i]) < B or i < 2:
        return path
    # Never introduce a target-facing cut across a corner.
    pt = path[i, :2]
    length = np.linalg.norm(pt)
    if (
        length <= L
        or length + 1.0e-4
        >= np.linalg.norm(np.diff(path[: i + 1, :2], axis=0), axis=1).sum()
    ):
        return path
    a = math.atan2(pt[1], pt[0])
    if abs(wrap(a - s.yaw)) >= math.pi / 2:
        return path
    first = np.linspace([0, 0, a], [*pt, a], int(math.ceil(length / D)) + 1)
    candidate = np.vstack((path[:1], first, path[i:]))
    if sweep(s, dense(candidate)) != "CLEAR":
        return path
    return candidate
