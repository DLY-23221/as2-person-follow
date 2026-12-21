"""Resolve projected overlaps using separate, current-frame person measurements.
This is an identity check. It never creates, erases or modifies any map cell.
"""
import math
import numpy as np
from depth43 import estimate, K
from scene55 import vision_reason, separated, finite
from sweep16 import DEFAULT


def _contained(box, other):
    """True when `other` is (nearly) fully inside `box`.

    A detector that splits one person into a full-body box plus a low
    confidence sub-box (legs / torso) yields two overlapping boxes. The
    smaller one is fully contained in the larger one and shares its depth,
    so it must not be treated as a separate rival.
    """
    w = box[2] - box[0]
    h = box[3] - box[1]
    return (
        other[0] >= box[0] - 0.02 * w
        and other[1] >= box[1] - 0.02 * h
        and other[2] <= box[2] + 0.02 * w
        and other[3] <= box[3] + 0.02 * h
    )


def ownership(masks, pixels):
    # One owner per lidar return. A pixel belonging to two masks is unusable.
    u,v = pixels.T
    take = np.flatnonzero((u>=0)&(u<1920)&(v>=0)&(v<1080))
    owner = np.full(len(u),-1,dtype=np.int32)
    for i,m in enumerate(masks):
        inside = take[m[v[take],u[take]]>0]
        owner[inside] = np.where(owner[inside]==-1,i,-2)
    return owner


def measure(pair, mask, selected):
    if np.count_nonzero(selected) < 25:
        return dict(status="INSUFFICIENT_UNIQUE", support=int(np.count_nonzero(selected)))
    _,base,uv,alt = pair
    # Use the same torso, depth layer, wall and cross-projection checks as the target.
    sub = np.arange(len(base)),base,uv,alt
    result, ids, _ = estimate(None, mask, projected39=sub, exclusive39=selected)
    note = {k:result[k] for k in ("status","support","x_m","y_m","range_m") if k in result}
    if note["status"] != "OK":
        return note
    if len(ids)<25 or result.get("review37")=="NEARER_LAYER":
        note.update(status="INSUFFICIENT_UNIQUE")
        return note
    # Keep the full forward extent of the accepted returns, not just their median.
    note.update(lo_m=float(base[ids,0].min()), hi_m=float(base[ids,0].max()))
    return note


def relation(target, other, box):
    if other["status"]!="OK":
        return "NO_SEPARATE_DEPTH"
    # 19 cm is the existing layer split used by depth43, not an occupancy rule.
    if other["lo_m"] > target["hi_m"] + .19:
        return "BEHIND"
    # Only call a lateral return separate when the full estimated box width
    # clears the target bearing and lies beyond the local swept horizon.
    x,y=other["x_m"],other["y_m"]
    side=abs(y*target["x_m"]-x*target["y_m"])/target["range_m"]
    radius=(box[2]-box[0])*.5*other["hi_m"]/K[0,0]
    horizon=.56 + math.hypot(DEFAULT.half_length+DEFAULT.clearance, DEFAULT.sweep_half_width)
    if other["lo_m"]>horizon and side-radius > DEFAULT.sweep_half_width:
        return "LATERAL"
    if other["hi_m"] < target["lo_m"]-.19:
        return "FOREGROUND"
    return "UNRESOLVED"


def review(r, masks, pair, target_indices):
    note = r["people39"] = dict(result="TARGET_OVERLAP", others=[])
    raw = (r.get("overlap_review") or {}).get("raw",[])
    target = [i for i,q in enumerate(raw) if q.get("track_id")==r["target_id"]]
    if (len(target)!=1 or len(masks)!=len(raw) or pair is None
            or any(m.shape!=(1080,1920) for m in masks)):
        note["reason"]="NO_MASK_MAPPING"
        return
    ti = target[0]
    orig,base,uv,alt = pair
    a,b=ownership(masks,uv),ownership(masks,alt)
    own = (a==ti)&(b==ti)&np.isin(orig,target_indices)
    if np.count_nonzero(own)<25:
        note["reason"]="NO_UNIQUE_TARGET"
        return
    target_points=base[own]
    x,y = np.median(target_points[:,:2],axis=0)
    if np.hypot(x-r["x_m"], y-r["y_m"])>.15:
        note["reason"]="TARGET_DEPTH_CONFLICT"
        return
    focus = note["target"] = dict(x_m=float(x),y_m=float(y),range_m=float(np.hypot(x,y)),
                                  lo_m=float(target_points[:,0].min()),hi_m=float(target_points[:,0].max()),
                                  support=len(target_points))
    resolved = set()
    for j,q in enumerate(raw):
        if j==ti or separated(r["box"],q["box"]):
            continue
        other = measure(pair,masks[j],(a==j)&(b==j))
        why=relation(focus,other,q["box"])
        note["others"].append(dict(index=j,track=q.get("track_id"),relation=why,**other))
        if why in ("BEHIND","LATERAL"):
            resolved.add(j)
        elif (
            why == "NO_SEPARATE_DEPTH"
            and q.get("track_id") is None
            and _contained(r["box"], q["box"])
            and finite(q.get("confidence"))
            and q["confidence"] < 0.30
        ):
            # A weak, untracked box fully inside the target box with no
            # measurable separate depth is a same-person split, not a rival.
            resolved.add(j)
    if not resolved:
        return
    # Recheck ALL contenders with the original ReID, mapping, and age constraints.
    # Only the pixel intersection of geometrically resolved boxes can be ignored.
    result=vision_reason(r,resolved39=resolved)
    note["result"]=result
    if result=="DISTINCT":
        r["identity_check"]=result
