"""Finite vertical planes on current, deskewed returns. Coordinates in mm."""
import numpy as np

BAND_MM = 12.
MIN_SPAN_MM = 300.
CORNER_SPAN_MM = 180.
MIN_RISE_MM = 180.
MIN_SUPPORT = 100
TRIALS = 64


def basis(plane):
    # The ground model is z = a*x + b*y + c in the current body frame.
    a,b = (0.,0.) if plane is None else plane[:2]
    up = np.array([-a,-b,1.],float)
    if not np.isfinite(up).all():
        raise ValueError("BAD_GROUND42")
    up /= np.linalg.norm(up)
    u = np.array([1.,0.,a])
    u /= np.linalg.norm(u)
    return np.stack((u,np.cross(up,u),up),axis=1)


def fit42(group, frame, *, min_fraction=0.5, min_span=MIN_SPAN_MM):
    """Gravity-constrained RANSAC. Each pair and the up vector define a 3D plane."""
    if len(group)<MIN_SUPPORT or np.ptp(group[:,3])<MIN_RISE_MM:
        return None
    xyz = group[:,:3] @ frame
    if np.linalg.norm(np.ptp(xyz[:,:2],axis=0))<min_span:
        return None
    rng = np.random.default_rng(642)
    small = xyz if len(xyz)<=512 else xyz[rng.choice(len(xyz),512,replace=False)]
    a,b = small[rng.integers(len(small),size=(2,TRIALS)),:2]
    edge=b-a
    lengths=np.linalg.norm(edge,axis=1)
    valid=lengths>=100.
    if not valid.any():
        return None
    normals=edge[valid,::-1]*[1.,-1.]/lengths[valid,None]
    offsets=np.sum(normals*a[valid],axis=1)
    errors=np.abs(small[:,:2]@normals.T-offsets)
    winner=int(np.argmax(np.maximum(1.-(errors/BAND_MM)**2,0.).sum(axis=0)))
    xy=xyz[:,:2]
    mask=np.abs(xy@normals[winner]-offsets[winner])<=BAND_MM
    for _ in range(2):
        if mask.sum()<MIN_SUPPORT:
            return None
        samples=xy[mask]
        mean=samples.mean(axis=0)
        zero=samples-mean
        normal=np.linalg.eigh(zero.T@zero)[1][:,0]
        offset=float(mean@normal)
        mask=np.abs(xy@normal-offset)<=BAND_MM
    if mask.sum()<max(MIN_SUPPORT,min_fraction*len(group)):
        return None
    if offset<0:
        normal=-normal
        offset=-offset
    along=np.array([-normal[1],normal[0]])
    t=xy[mask]@along
    z=xyz[mask,2]
    lo,hi=np.percentile(t,[2,98])
    bottom,top=np.percentile(z,[5,95])
    rise=top-bottom
    if hi-lo<min_span or rise<MIN_RISE_MM:
        return None
    # Reject a horizontal shelf plus a single vertical stick or a narrow edge.
    bins=np.clip(((t-lo)*4/(hi-lo)).astype(int),0,3)
    if sum(len(v)>=8 and np.ptp(v)>=120 for v in (z[bins==j] for j in range(4)))<3:
        return None
    n=frame[:,:2]@normal
    endpoints=np.outer([lo,hi],frame[:,:2]@along)+offset*n+np.median(z)*frame[:,2]
    meta=dict(normal_xyz=n.round(6).tolist(),offset_mm=round(offset,2),
              span_mm=round(float(hi-lo),1),rise_mm=round(float(rise),1),
              ends_mm=endpoints.round().astype(int).tolist(),
              p95_mm=round(float(np.percentile(np.abs(xy[mask]@normal-offset),95)),2),
              support=int(mask.sum()),total=len(group))
    return mask,meta


def surfaces42(group, frame):
    """Prefer a verified corner. Separate horizontal clutter before a second try."""
    faces, rest = _surfaces42(group, frame)
    if (len(faces) == 2 or len(group) < 2 * MIN_SUPPORT
            or len(rest) < MIN_SUPPORT or np.ptp(group[:, 3]) < MIN_RISE_MM):
        return faces, rest
    # A shelf attached to a corner can outvote either face in a single global
    # RANSAC. Restrict the retry to columns with measured vertical structure.
    xyz = group[:, :3] @ frame
    ij = np.floor(xyz[:, :2] / 40.).astype(np.int32)
    ij -= ij.min(axis=0)
    stride = int(ij[:, 1].max()) + 1
    size = (int(ij[:, 0].max()) + 1) * stride
    if size > 65536:
        return faces, rest
    k = ij[:, 0] * stride + ij[:, 1]
    low = np.full(size, np.inf)
    high = np.full(size, -np.inf)
    np.minimum.at(low, k, xyz[:, 2])
    np.maximum.at(high, k, xyz[:, 2])
    upright = (high - low)[k] >= 120.
    n = np.count_nonzero(upright)
    if n < max(2 * MIN_SUPPORT, .50 * len(group)) or n == len(group):
        return faces, rest
    pair, residual = _surfaces42(group[upright], frame)
    if len(pair) != 2 or n - len(residual) < max(.50 * len(group), len(group) - len(rest)):
        return faces, rest
    # Return all non-wall points for independent connectivity and persistence.
    for _, model in pair:
        model["vertical_retry63"] = True
    return pair, np.concatenate((residual, group[~upright]))


def _surfaces42(group, frame):
    """Extract one dominant wall or a pair of observed, intersecting walls."""
    first = fit42(group, frame, min_fraction=0.25, min_span=CORNER_SPAN_MM)
    if first is None:
        return [], group
    mask, model = first
    wall = group[mask]
    residual = group[~mask]
    other = fit42(residual, frame, min_fraction=0.25, min_span=CORNER_SPAN_MM)
    if other is not None:
        second, model2 = other
        support = len(wall) + model2["support"]
        normals = np.array([model["normal_xyz"], model2["normal_xyz"]]) @ frame[:, :2]
        spans = model["span_mm"], model2["span_mm"]
        max_dot = 0.5 if min(spans) >= MIN_SPAN_MM else np.sin(np.deg2rad(15))
        if (support >= 0.65 * len(group) and max(spans) >= MIN_SPAN_MM
                and abs(normals[0] @ normals[1]) <= max_dot):
            corner = np.linalg.solve(normals, [model["offset_mm"], model2["offset_mm"]])
            faces = [(wall, model), (residual[second], model2)]
            if all(np.linalg.norm(points[:, :3] @ frame[:, :2] - corner, axis=1).min()
                   <= 80.0 for points, _ in faces):
                return faces, residual[~second]
    if len(wall) >= 0.5 * len(group) and model["span_mm"] >= MIN_SPAN_MM:
        return [(wall, model)], residual
    return [], group


def bounds42(g,ij,inverse,normal):
    """Outer bounds on measured plane cells, never a line extrapolated past an end.

    Preserve a full raster interval along the main tangent. On the dominant
    normal axis enclose all samples, plus a 12 mm fit allowance and the effect
    of slope over the unobserved part of that cell. Integer mm rounding is outward.
    """
    axis=int(abs(normal[1])>abs(normal[0]))
    other=1-axis
    slope=abs(normal[other]/normal[axis])
    r=np.arange(len(ij))
    lo=np.full(len(r),np.inf)
    hi=-lo
    np.minimum.at(lo,inverse,g[:,axis])
    np.maximum.at(hi,inverse,g[:,axis])
    extra=np.ceil(BAND_MM+50*slope)
    centres=ij*50
    low=centres-25
    high=centres+25
    # Do not shrink a cell along a direction with large slope uncertainty.
    low[:,axis]=np.maximum(low[:,axis],np.floor(lo-extra))
    high[:,axis]=np.minimum(high[:,axis],np.ceil(hi+extra))
    return np.column_stack((ij,low,high)).astype(int).tolist()


def lookup42(audit):
    # When another obstacle or a drop shares a cell, keep the full cell.
    boxes={}
    coarse=set()
    for g in audit.get("clusters",()):
        if g["decision"]!="CONFIRMED":
            continue
        if g.get("soft"):
            continue
        if g.get("kind42")!="WALL":
            coarse.update(map(tuple,g["cells"]))
            continue
        for i,j,x,y,u,v in g["bounds42"]:
            key=i,j
            if key in boxes:
                a,b,c,d=boxes[key]
                x,y,u,v=min(a,x),min(b,y),max(c,u),max(d,v)
            boxes[key]=x,y,u,v
    return {k:v for k,v in boxes.items() if k not in coarse}
