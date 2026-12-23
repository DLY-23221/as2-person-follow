"""Connect an observed opening to the current pose using the normal body model."""
from dataclasses import dataclass
import math

import numpy as np

from grid50 import B, D, L, PASSAGE, inside, rot, wrap
from lattice50 import corridor56, dense, sweep
from pivot61 import free


@dataclass(frozen=True)
class Crossing:
    points: np.ndarray   # entry, throat, tail-clear exit
    heading: float
    normal: float
    width: float
    depth: float


def live_cells(s):
    if not hasattr(s, "occupied63"):
        return np.empty((0,2))
    from path6 import MID
    cells = (np.argwhere(s.occupied63 | s.warning63)-MID)*D
    return cells @ rot(s.yaw).T


def clearance(s, poses, live):
    # Never infer a free passage from the distance field alone.
    local = s.relative(poses[:, :2])
    new = (local[:,0] > 0) & ((local[:,0] > L) | (abs(local[:,1]) > B))
    ij = s.cells(poses[new, :2])
    if not inside(ij).all() or not s.known[tuple(ij.T)].all():
        return 0.
    if sweep(s,poses) != "CLEAR" or not free(live,poses,.009):
        return 0.
    return corridor56(s,poses)


def tail_radius(delta):
    return L*abs(math.cos(delta)) + B*abs(math.sin(delta)) + D/math.sqrt(2) + .009


def remaining(s, crossing, approach):
    """Rebuild the unexecuted path at the measured pose, including turns."""
    entry, center, exit_point = crossing.points
    heading = crossing.heading
    nodes = [[0.,0.,s.yaw]]
    if approach:
        initial = math.atan2(entry[1],entry[0])
        nodes += [[0.,0.,initial],[*entry,initial],[*entry,heading]]
    else:
        nodes.append([0.,0.,heading])
    if center @ rot(heading)[:,0] > 0:
        nodes.append([*center,heading])
    nodes.append([*exit_point,heading])
    return dense(np.asarray(nodes))


def connect(s, opening, person, live=None):
    """Check alternative incidence angles against finite walls and current hits."""
    if live is None:
        live = live_cells(s)
    best = None
    merit = -math.inf
    center = opening.center
    normal = rot(opening.angle)[:,0]
    if (person-center) @ normal <= .10:
        return None
    for delta in (0., -.12, .12, -.24, .24, -.36, .36):
        heading = wrap(opening.angle+delta)
        axis = rot(heading)[:,0]
        # Start alignment before the nose reaches the jamb. Keep half a
        # half-width for the transition between the two tangents.
        reserve = (tail_radius(delta)+.5*B) / math.cos(delta)
        entry = center - reserve*axis
        exit_point = center + (reserve+opening.depth/math.cos(delta))*axis
        points = np.array([entry,center,exit_point])
        # An entrance already beside the body requires a forward connector,
        # never reverse along an unverified line to reach a waypoint.
        approach = float(entry @ axis) > .06 and np.linalg.norm(entry) > .08
        if approach and (entry @ rot(s.yaw)[:,0] <= 0 or abs(wrap(
                math.atan2(entry[1],entry[0])-s.yaw)) > 1.18):
            continue
        if not approach and abs(center @ rot(heading)[:,1]) > .10:
            continue
        if np.linalg.norm(person-exit_point) >= np.linalg.norm(person)-.10:
            continue
        candidate = Crossing(points,heading,opening.angle,opening.width,opening.depth)
        poses = remaining(s,candidate,approach)
        width = clearance(s,poses,live)
        if width < PASSAGE:
            continue
        turn = abs(wrap(heading-s.yaw))
        if approach:
            first = math.atan2(entry[1],entry[0])
            turn = abs(wrap(first-s.yaw)) + abs(wrap(heading-first))
        score = min(.75,width) - .08*turn - .20*abs(delta)
        if score > merit:
            best, merit = candidate,score
        if delta == 0. and turn < .18:
            break
    return best
