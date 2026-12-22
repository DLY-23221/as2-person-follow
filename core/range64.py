"""Sparse range image over original laser samples, before Euclidean clustering."""
import numpy as np
from path6 import ROT32, TL32


class EdgeViews:
    """Validate isolated depth edges by parallax in either travel direction."""
    def __init__(self):
        self.views = []
        self.last = None

    def update(self, seq, t, pose, sensor_xyz, body_xyh, candidate):
        from scipy.spatial import cKDTree
        result = np.zeros(len(candidate),bool)
        pose = np.asarray(pose,float)
        if pose.shape!=(3,) or not np.isfinite(pose).all():
            self.views.clear()
            self.last = None
            return result
        if self.last is not None:
            prev,stamp,p = self.last
            if (prev+1 != seq or not .04<=t-stamp<=.165 or
                    np.linalg.norm(p[:2]-pose[:2])>.14 or abs(p[2]-pose[2])>.12):
                self.views.clear()
        self.last = seq,t,pose.copy()
        self.views = [q for q in self.views if t-q[0]<=4.]
        c,s = np.cos(pose[2]),np.sin(pose[2])
        R = np.array([[c,s],[-s,c]])
        loc = np.flatnonzero(candidate)
        if len(loc):
            sensor = sensor_xyz[loc]
            world = body_xyh[loc].copy()
            world[:,:2] = world[:,:2] @ R + pose[:2]
            hits = np.zeros(len(loc),int)
            veto = np.zeros(len(loc),bool)
            for _,old,edges,measured in self.views:
                baseline = (pose[:2]-old[:2]) @ R.T
                if (not .10<=abs(baseline[0])<=.40 or abs(baseline[1])>.09
                        or abs(pose[2]-old[2])>.18):
                    continue
                # Any positive surface at the world position vetoes the
                # inference, including a long wall parallel to the robot.
                veto |= measured.query(world,distance_upper_bound=.04)[0]<.04
                hits += edges.query(sensor,distance_upper_bound=.018)[0]<.018
            result[loc] = (hits>=3) & ~veto
        if not self.views or np.linalg.norm(self.views[-1][1][:2]-pose[:2])>=.025:
            nearby = body_xyh[(abs(body_xyh[:,:2])<=1.15).all(axis=1)].copy()
            nearby[:,:2] = nearby[:,:2] @ R + pose[:2]
            self.views.append((t,pose.copy(),cKDTree(sensor_xyz[loc]),cKDTree(nearby)))
            self.views = self.views[-16:]
        return result


def segment(points, rays, *, history=None):
    """Separate range streaks, without declaring any of their cells free.

    Keep the original CDR ring labels. Row numbers need not be in physical
    elevation order. Along a row, compute the actual included angle in 3-D.
    Only legacy samples lacking a CDR source use reconstructed directions.
    """
    near = ((points[:,4] > 0) & (np.abs(points[:,0]) <= 1750)
            & (np.abs(points[:,1]) <= 1500))
    idx = np.flatnonzero(near)
    result = np.zeros(len(points),bool)
    diag = dict(source="ring", links=0, detached=0, rings=0)
    if rays is None:
        xyz = (points[idx,:3] * .001 - TL32) @ ROT32.T
        elevation = np.rad2deg(np.arctan2(xyz[:,2],np.hypot(xyz[:,0],xyz[:,1])))
        ids = np.argsort(elevation)
        labels = np.zeros(len(ids),int)
        if len(ids):
            labels[ids] = np.r_[0,np.cumsum(np.diff(elevation[ids])>.35)]
        diag["source"] = "estimated"
    elif "ring" not in rays or "laser_xyz" not in rays:
        return result, dict(diag,source="unavailable")
    else:
        xyz, labels = rays["laser_xyz"][idx], rays["ring"][idx]
    if len(idx)<4:
        return result,diag
    az = np.arctan2(xyz[:,1],xyz[:,0])
    depth = np.linalg.norm(xyz,axis=1)
    order = np.lexsort((depth,az,labels))
    r, a, ids = depth[order], az[order], idx[order]
    row = labels[order]
    diag["rings"] = 1+int(np.count_nonzero(row[:-1]!=row[1:]))
    delta = np.diff(r)
    da = np.diff(a)
    connected = ((row[:-1] == row[1:]) & (da > 1e-5) & (da < .025)
                 & (r[:-1] > .05) & (r[1:] > .05))
    # beta < 18 degrees. Derive sin and cos from the unit-vector chord,
    # avoiding cancellation and one atan2 per neighbour.
    unit = xyz[order] / np.maximum(.001,r[:,None])
    dif = np.diff(unit,axis=0)
    one_minus_cos = .5*np.einsum("ij,ij->i",dif,dif)
    sine = np.sqrt(np.maximum(0.,one_minus_cos*(2.-one_minus_cos)))
    short = np.minimum(r[:-1],r[1:])
    steep = (connected & (one_minus_cos < .00045) & (abs(delta) > .009)
             & (short*sine < np.tan(np.deg2rad(18.))*(abs(delta)+short*one_minus_cos)))
    diag["links"] = int(steep.sum())
    # A single discontinuity (e.g. a box edge) never detaches anything.
    # Require three successive steep links of the same polarity, spanning
    # roughly 9 cm. Retain the farther endpoint and any local depth plateau.
    run = (steep[:-2] & steep[1:-1] & steep[2:] &
           (delta[:-2]*delta[1:-1]>0) & (delta[1:-1]*delta[2:]>0)
           & (abs(r[3:]-r[:-3]) >= .089))
    starts = np.flatnonzero(run)
    # A deep range ramp can disappear into a gap and reappear on its
    # opposite edge. Use real row labels on the whole scan, even if the
    # component eventually yields one or zero fitted faces.
    from corner63 import paired_slopes
    if diag["links"] >= 6:
        elevation = np.rad2deg(np.arctan2(xyz[:,2],np.hypot(xyz[:,0],xyz[:,1])))
        paired = paired_slopes(angles=(elevation,np.rad2deg(az),depth*1000.,labels))
        result[idx[paired]] = True
        diag["paired"] = int(paired.sum())
    if not len(starts) and not result.any() and history is None:
        return result,diag
    take = starts + (delta[starts] < 0)
    for j in range(3):
        result[ids[take+j]] = True
    if history is not None and rays is not None:
        views,seq,t,pose = history
        weak = np.zeros(len(points),bool)
        links = np.flatnonzero(steep & (short<.50))
        weak[ids[links+(delta[links]<0)]] = True
        if "protected" in rays:
            weak[rays["protected"]] = False
        fixed = views.update(seq,t,pose,rays["laser_xyz"],points[:,[0,1,3]]*.001,weak)
        diag["parallax"] = int((fixed & ~result).sum())
        result |= fixed
    flat = np.flatnonzero(connected & (abs(delta)<=.009))
    result[ids[flat]] = False
    result[ids[flat+1]] = False
    if rays is not None and "protected" in rays:
        result[rays["protected"]] = False
    # Preserve upright columns and returns from a locally dense surface.
    # Column support is evaluated in deskewed coordinates across laser rows.
    p = points[idx]
    xy = np.floor_divide(p[:,:2],30)
    key = (xy[:,0]+64)*128+xy[:,1]+64

    # Require continued support, not just two discrete height layers.
    height = np.floor(p[:,3]/30.).astype(int)
    stride = int(np.ptp(height))+2
    vox = np.unique(key.astype(np.int64)*stride+height-height.min())
    vertical = np.flatnonzero(vox[4:]-vox[:-4]==4)
    solid = np.bincount(key,minlength=16384)>=35
    solid[vox[vertical]//stride] = True
    result[idx[solid[key]]] = False
    diag["detached"] = int(result.sum())
    return result,diag


def edge_groups(edge, rays, minimum):
    """Rebuild only surface-consistent links. Never reconnect every pair
    within 40 mm across a range discontinuity in a detached component.
    """
    from scipy.spatial import cKDTree
    from strict32 import unique_xyz, pair_components
    if len(edge) < minimum:
        return
    edge = edge[unique_xyz(edge[:,:3])[0]]
    if len(edge) < minimum:
        return
    measured = rays is not None and "laser_xyz" in rays and "ring" in rays
    if measured:
        src = edge[:,5].astype(int)
        xyz = rays["laser_xyz"][src]*1000.
    else:
        xyz = edge[:,:3]-TL32*1000.
    distance = np.linalg.norm(xyz,axis=1)
    unit = xyz/np.maximum(distance[:,None],1.)
    pairs = cKDTree(edge[:,:3]).query_pairs(20.,output_type="ndarray")
    i,j = pairs.T
    chord = np.linalg.norm(unit[i]-unit[j],axis=1)
    # Require local cross-beam support at comparable depth. The small
    # millimetre allowance covers quantization on tiny included angles.
    cross = chord*np.minimum(distance[i],distance[j])
    valid = (chord < .045) & (abs(distance[i]-distance[j]) <= np.minimum(10.,2.+cross))
    _,labels = pair_components(len(edge),pairs[valid])
    for group in np.flatnonzero(np.bincount(labels) >= minimum):
        take = labels==group
        if measured and np.unique(rays["ring"][src[take]]).size < 2:
            continue
        yield edge[take]
