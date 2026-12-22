"""Sparse, height-aware free evidence for the tips of broad lateral groups.

This layer can retire its own historical hits only. It cannot set floor,
clear a live return or clear an old wall/independent object by association.
"""
import numpy as np
from scipy.spatial import cKDTree
from path6 import indices, MID
from grid50 import D, M, rot


def crossed(target, starts, direction, length, rings, all_hits):
    # Every measured point needs same-height through-rays from distinct rings.
    # A real endpoint (including a pending return) wins over free evidence.
    if (all_hits.query(target,distance_upper_bound=.035)[0]<.035).any():
        return False
    # Restrict the expensive per-point check to the cone through this patch.
    # An enclosing sphere avoids rejecting a true ray at a cell edge.
    midpoint = target.mean(axis=0)
    radius = np.linalg.norm(target-midpoint,axis=1).max()+.015
    rel = midpoint-starts
    project = np.einsum("ij,ij->i",rel,direction)
    pick = (np.einsum("ij,ij->i",rel,rel)-project**2 <= radius**2)
    if not pick.any():
        return False
    starts,direction,length,rings = starts[pick],direction[pick],length[pick],rings[pick]
    for centre in target:
        offset = centre-starts
        along = np.einsum("ij,ij->i",offset,direction)
        perp2 = np.einsum("ij,ij->i",offset,offset)-along**2
        near = (perp2 < .015**2) & (along > .08)
        if np.any(near & (length <= along+.10)):
            return False
        if len(np.unique(rings[near])) < 2:
            return False
    return True


def tip_cells(audit):
    tips, deny = set(), set()
    for group in audit["clusters"]:
        cells = {tuple(v) for v in group["cells"] if 0 < v[0] <= 24 and abs(v[1])<=14}
        if (group["decision"]=="CONFIRMED" and group["kind42"] in ("BRANCH","BULK")
                and group["points"]>=400 and group["sign"]>0
                and not group.get("protect") and not group.get("soft")):
            centre = group["centre_mm"]
            eligible = {v for v in cells if abs(centre[1])-50*abs(v[1]) >= 150}
            deny.update(cells-eligible)
            deny.update(eligible & tips)
            tips.update(eligible)
        else:
            deny.update(cells)
    deny.update(map(tuple,audit["range64"].get("EDGE_UNCERTAIN",())))
    return tips-deny


class RayMemory:
    def __init__(self):
        self.entries = {}
        self.last = None

    def update(self, grid, world, pose, t, index, old, new, wall, raw, hits, veto):
        scan = getattr(world,"scan64",None)
        diag = getattr(world,"diag",{})
        audit = diag.get("evidence19",{})
        if (not scan or "origin" not in scan or "ring" not in scan or
                not diag.get("registered") or "range64" not in audit or
                not hasattr(world,"points64")):
            self.entries.clear()
            self.last = None
            return
        ns = diag.get("scan_ns",round(t*1.e9))
        if self.last is not None:
            last, stamp = self.last
            if not .04 <= t-last <= .165 or not 40000000 <= ns-stamp <= 165000000:
                self.entries.clear()
        self.last = t, ns
        points = world.points64
        rings = scan["ring"]
        stats = audit["range64"]
        stats.update(ray_free64=[], ray_checks=0)
        tip = tip_cells(audit)
        if not (tip or self.entries):
            return
        R = rot(pose[2])
        current = {}
        if tip:
            body = np.column_stack(indices(points[:,0]/1000.,points[:,1]/1000.))-MID
            codes = body[:,0]*1000+body[:,1]
            tip = sorted(tip)
            ij = index(np.asarray(tip)*D @ R.T + pose[:2])
            for key, cell in zip(tip,ij):
                if not (0<=cell).all() or (cell>=len(wall)).any():
                    continue
                key_map = tuple(cell)
                if not new[key_map]:
                    continue
                rows = np.flatnonzero(codes==key[0]*1000+key[1])
                if (not 1<=len(rows)<=20 or np.any(points[rows,4]<0)
                        or np.ptp(points[rows,3])>=120 or
                        ("protected" in scan and scan["protected"][rows].any())):
                    continue
                pts = points[rows][:,[0,1,3]]*.001
                pts[:,:2] = pts[:,:2] @ R.T + pose[:2]
                current[key_map] = pts if key_map not in current else None

        # Do not relabel a mixed historical cell as a weak tip. A cell in
        # map coordinates can have several different body-frame sources.
        if current:
            mapped = [tuple(k) for k in index(hits)]
            from collections import Counter
            counts = Counter(mapped)
            current = {k:v for k,v in current.items() if v is not None and counts[k]==1}
        retained = {}
        trees = None
        checked = 0
        for key,(samples,confidence,stamp) in self.entries.items():
            cell = np.asarray(key)-grid.corner
            if (cell<0).any() or (cell>=len(wall)).any():
                continue
            k = tuple(cell)
            if new[k] or wall[k]!=stamp or not old[k]:
                continue
            through = False
            if raw[k]!=t and not veto[k] and len(points) and checked < 12:
                if trees is None:
                    all_xyz = points[:,[0,1,3]]*.001
                    safe = points[:,4]>0
                    # Uncertain endpoints cannot certify free space.
                    if hasattr(world,"edge_mask64"):
                        safe &= ~world.edge_mask64
                    if "protected" in scan:
                        safe &= ~scan["protected"]
                    sensor = scan["origin"][safe].astype(float)
                    a,b,c = diag["plane"]
                    sensor[:,2] -= sensor[:,0]*a+sensor[:,1]*b+c
                    delta = all_xyz[safe]-sensor
                    length = np.linalg.norm(delta,axis=1)
                    direction = delta/np.maximum(length[:,None],1.e-6)
                    trees = sensor,direction,length,rings[safe],cKDTree(all_xyz)
                local = samples.copy()
                local[:,:2] = (local[:,:2]-pose[:2]) @ R
                checked += 1
                through = crossed(local,*trees)
            # Bounded evidence score. Three consecutive independent free
            # scans are needed. Any gap or conflicting measurement resets it.
            confidence = confidence-1 if through else 3
            if confidence<=0:
                wall[k] = -np.inf
                stats["ray_free64"].append((cell-M).tolist())
            else:
                retained[key] = samples,confidence,stamp
        for k,pts in current.items():
            key = tuple(np.array(k)+grid.corner)
            if not old[k] or key in self.entries:
                # Track actual measured support instead of the entire raster
                # column. The newest confirmed hit resets all free votes.
                retained[key] = pts,3,t
        self.entries = retained
        stats["ray_checks"] = checked
