"""Finite jambs and opening hypotheses from one odometry-aligned map revision.

All coordinates are in the Scene frame. A hypothesis never clears cells or
certifies motion. Cell centres, not raw lidar point counts, support the lines.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from grid50 import B, D, M, PASSAGE, rot, wrap


@dataclass(frozen=True)
class Opening:
    center: np.ndarray
    angle: float
    width: float
    depth: float
    ends: np.ndarray


def contours(s):
    """Split ordered contours by line error, merge collinear subdivisions."""
    radius = 46
    origin = M - radius
    roi = s.occ[origin:M+radius+1, origin:M+radius+1].astype(np.uint8)
    curves, _ = cv2.findContours(roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    lines = []
    for curve in curves:
        if len(curve) < 5:
            continue
        # Douglas-Peucker on the finite raster boundary. The second pass
        # merges the small kinks left by staircase corners.
        split = cv2.approxPolyDP(curve, .65, True)
        vertices = cv2.approxPolyDP(split, 1., True)[:,0,::-1]
        if len(vertices) < 2:
            continue
        points = curve[:,0,::-1]
        # Never use an artificial end at the edge of the crop as a jamb.
        inside = ((points > 0) & (points < 2*radius)).all(axis=1)
        if not inside.any():
            continue
        ends = (vertices-radius)*D + s.offset
        if np.max(np.linalg.norm(ends-np.roll(ends,1,axis=0),axis=1)) < .14:
            continue
        lines.append(((points[inside]-radius)*D+s.offset, ends))
    return lines


def openings(s, person):
    """Find short cross-sections separating the robot from the current target."""
    distance = float(np.linalg.norm(person))
    if distance < .65:
        return []
    # Most frames are open space or have only one wall. Avoid contour work.
    near = s.hits[(abs(s.hits) < 2.25).all(axis=1)]
    if len(near) < 6:
        return []
    forward = person/distance
    side = np.array([-forward[1],forward[0]])
    xy = near @ np.column_stack((forward,side))
    band = xy[(xy[:,0] > .10) & (xy[:,0] < min(distance,2.15)),1]
    if not ((band > 0).any() and (band < 0).any()):
        return []
    left, right = [], []
    for points, ends in contours(s):
        x, y = points @ forward, points @ side
        window = (x > .10) & (x < min(distance,2.15)) & (abs(y) <= 1.1)
        for sign, group in ((1,left),(-1,right)):
            pts = points[window & (sign*y > 0)]
            if len(pts) >= 2:
                group.append((float(np.min(pts @ forward)),pts,ends))
    # Bound the work in rooms with many independent objects.
    candidates = []
    for _, a, ea in sorted(left,key=lambda r:r[0])[:4]:
        for _, b, eb in sorted(right,key=lambda r:r[0])[:4]:
            dist = cdist(a,b)
            i,j = np.unravel_index(dist.argmin(),dist.shape)
            separation = float(dist[i,j])
            if not PASSAGE+D <= separation <= 1.16:
                continue
            normal = (a[i]-b[j])/separation
            axis = np.array([normal[1],-normal[0]])
            angle = math.atan2(axis[1],axis[0])
            if axis @ forward < .42 or abs(wrap(angle-s.yaw)) > 1.22:
                continue
            width = separation - D*float(np.abs(normal).sum())
            if width < PASSAGE:
                continue
            # Prefer the first pair on parallel faces, independent of contour order.
            ii,jj = np.where(dist <= separation+1e-6)
            k = int(np.argmin((a[ii]+b[jj]) @ axis))
            u,w = a[ii[k]],b[jj[k]]
            if min(np.linalg.norm(ea-u,axis=1).min(),np.linalg.norm(eb-w,axis=1).min()) > .15:
                continue
            center = (u+w)*.5
            if center @ axis < .12 or (person-center) @ axis <= .10:
                continue
            # The goal ray must intersect this opening, not a gap off to the side.
            hit = forward * ((center @ axis)/(forward @ axis))
            if abs((hit-center) @ normal) > separation*.5:
                continue
            across = np.linspace(w,u,max(4,int(separation/.025)))
            idx = tuple(s.cells(across).T)
            if s.occ[idx][2:-2].any():
                continue
            # Local EDT ridge. Prefer the geometric centre on tied plateaus.
            probe = center + np.arange(-2,3)[:,None]*D*normal
            ij = tuple(s.cells(probe).T)
            clearance = s.dist[ij]
            if clearance.max() < B:
                continue
            best = int(np.argmax(clearance-.35*np.abs(np.arange(-2,3))*D))
            center = probe[best]
            lips = np.vstack((a-u,b-w))
            lengths = lips[abs(lips @ normal) <= D*1.5] @ axis
            depth = float(np.clip(lengths.max(initial=0.),0.,1.6))
            candidates.append(Opening(center,angle,width,depth,np.array([u,w])))
    return sorted(candidates,key=lambda g: float(np.linalg.norm(g.center)))[:2]
