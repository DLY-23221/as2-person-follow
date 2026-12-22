"""Finite vertical planes on current, deskewed returns. Coordinates in mm."""
import numpy as np

BAND_MM = 12.
MIN_SPAN_MM = 300.
CORNER_SPAN_MM = 180.
MIN_RISE_MM = 180.
MIN_SUPPORT = 100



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
    """Deterministic line voting in the ground basis, followed by orthogonal regression."""
    if len(group)<MIN_SUPPORT or np.ptp(group[:,3])<MIN_RISE_MM:
        return None
    xyz = group[:,:3] @ frame
    if np.linalg.norm(np.ptp(xyz[:,:2],axis=0))<min_span:
        return None
    seed = _hough_distances(xyz[:,:2])
    if seed is None:
        return None
    mask = seed[:,0] <= 1.5*BAND_MM
    return _refine42(xyz, frame, mask, min_fraction, min_span)


def _percentiles64(values, *levels):
    """Linear interpolation on finite 1-D arrays, using only required ranks."""
    ranks = [(len(values)-1)*(p/100.) for p in levels]
    ids = [int(p) for p in ranks]
    upper = [min(i+1, len(values)-1) for i in ids]
    part = np.partition(values, ids+upper)
    result = []
    for rank, i, j in zip(ranks, ids, upper):
        f = rank-i
        delta = part[j]-part[i]
        result.append(part[i]+f*delta if f<.5 else part[j]-(1.-f)*delta)
    return result


def _refine42(xyz, frame, mask, min_fraction, min_span, *, layered=False):
    xy = xyz[:,:2]
    for _ in range(2):
        if mask.sum()<MIN_SUPPORT:
            return None
        samples=xy[mask]
        mean=samples.mean(axis=0)
        zero=samples-mean
        normal=np.linalg.eigh(zero.T@zero)[1][:,0]
        offset=float(mean@normal)
        mask=np.abs(xy@normal-offset)<=BAND_MM
    if mask.sum()<max(MIN_SUPPORT,min_fraction*len(xyz)):
        return None
    if offset<0:
        normal=-normal
        offset=-offset
    along=np.array([-normal[1],normal[0]])
    t=xy[mask]@along
    z=xyz[mask,2]
    lo,hi=_percentiles64(t,2,98)
    # A truncated layer can have a strong lower wall with most samples
    # close to the ground. Keep 180 mm and the per-section height checks.
    bottom,top=_percentiles64(z,*((2,98) if layered and len(z)>=300 else (5,95)))
    rise=top-bottom
    if hi-lo<min_span or rise<MIN_RISE_MM:
        return None
    # Reject a horizontal shelf plus a single vertical stick or a narrow edge.
    bins=np.clip(((t-lo)*4/(hi-lo)).astype(int),0,3)
    if sum(len(v)>=8 and np.ptp(v)>=120 for v in (z[bins==j] for j in range(4)))<3:
        return None
    n=frame[:,:2]@normal
    endpoints=np.outer([lo,hi],frame[:,:2]@along)+offset*n+np.median(z)*frame[:,2]
    meta=dict(method63="HOUGH_TLS",normal_xyz=n.round(6).tolist(),offset_mm=round(offset,2),
              span_mm=round(float(hi-lo),1),rise_mm=round(float(rise),1),
              ends_mm=endpoints.round().astype(int).tolist(),
              p95_mm=round(float(_percentiles64(np.abs(xy[mask]@normal-offset),95)[0]),2),
              support=int(mask.sum()),total=len(xyz))
    if min_span < CORNER_SPAN_MM and hi-lo < CORNER_SPAN_MM:
        meta["seed_only63"] = True
    return mask,meta


# Coarse directions only. Raw points must still pass the original 12 mm fit.
_ANGLES63 = np.arange(60) * (np.pi / 60)
_NORMALS63 = np.stack((np.cos(_ANGLES63), np.sin(_ANGLES63)))


def spatial_seeds63(xy):
    """Find two non-parallel directions with equal votes per occupied column."""
    if len(xy) < 10:
        return None
    origin = xy.mean(axis=0)
    local = xy - origin
    radius = int(np.ceil(np.linalg.norm(local, axis=1).max() / 40.)) + 2
    if radius > 256:
        return None
    width = 2 * radius + 1
    # Three adjacent bins smooth the 4 cm quantization. Clip a dense bin's
    # influence by counting columns, never the number of returns in a column.
    bins = np.rint((local @ _NORMALS63) / 40.).astype(int) + radius
    bins += np.arange(len(_ANGLES63)) * width
    use = np.ones(len(xy), bool)
    seeds = []
    for _ in range(2):
        hist = np.bincount(bins[use].ravel(), minlength=width*len(_ANGLES63))
        hist = hist.reshape(-1,width)
        score = hist[:,:-2] + 2*hist[:,1:-1] + hist[:,2:]
        if seeds:
            score[abs(seeds[0][0] @ _NORMALS63) > .56] = 0
        i, j = np.unravel_index(np.argmax(score), score.shape)
        normal = _NORMALS63[:,i]
        offset = (j + 1 - radius)*40.
        take = use & (np.abs(local @ normal - offset) <= 60.)
        if take.sum() < 5:
            return None
        samples = local[take]
        mean = samples.mean(axis=0)
        delta = samples - mean
        normal = np.linalg.eigh(delta.T @ delta)[1][:,0]
        if np.ptp(delta @ [-normal[1], normal[0]]) < 140.:
            return None
        seeds.append((normal, float((origin+mean) @ normal)))
        use &= np.abs((local-mean) @ normal) > 55.
    return seeds


def _spatial_corner(group, frame, xyz, column, active):
    # A dense short object can dominate point voting. Retry by giving
    # each vertically supported column one vote in the ground plane.
    count = np.bincount(column)
    centres = np.column_stack([np.bincount(column, weights=v)[active]
                               for v in xyz[:,:2].T]) / count[active,None]
    seeds = spatial_seeds63(centres)
    if seeds is None:
        return None
    errors = np.column_stack([np.abs(xyz[:,:2] @ normal - offset) for normal,offset in seeds])
    second = errors[:,1] < errors[:,0]
    models = []
    for j in (0,1):
        pick = (second == j) & (errors[:,j] <= 60.)
        seed = fit42(group[pick], frame, min_span=CORNER_SPAN_MM - 2*BAND_MM,
                     min_fraction=.25)
        if seed is None:
            return None
        models.append(seed[1])
    pair = _joint_corner(group, frame, *models)
    if pair is None or not _verified_corner(pair[0], len(group), frame):
        return None
    for _, model in pair[0]:
        model["spatial_refit63"] = True
    return pair


# Independently vote for line directions within a coherent height layer.
# The vote is deterministic. Only the measurements, never a filled outline,
# can become wall inliers or contribute to a collision boundary.
_THETA = np.deg2rad(np.arange(0., 180., 2.))
_HOUGH = np.stack((np.cos(_THETA), np.sin(_THETA)))


def _height_cut(group, review=False):
    if len(group) < 3 * MIN_SUPPORT:
        return None
    h = group[:, 3]
    if np.ptp(h) < 2 * MIN_RISE_MM + 40:
        return None
    start = float(h.min())
    bins = ((h-start) / 20.).astype(int)
    if bins.max() > 256:
        return None
    count = np.bincount(bins)
    profile = np.convolve(count, [1.,2.,1.], mode="same")
    # Find an interior valley between substantial density peaks. Do not
    # split a continuous wall merely because its lower part is denser.
    half = int(np.ceil(MIN_RISE_MM / 20.))
    k = np.arange(half+1, len(count)-half)
    if not len(k):
        return None
    left = np.maximum.accumulate(profile)[k-3]
    right = np.maximum.accumulate(profile[::-1])[::-1][k+3]
    ratio = profile[k] / np.maximum(1., np.minimum(left, right))
    best = int(np.argmin(ratio))
    if ratio[best] > (.60 if review else .40):
        return None
    cut = start + 20.*k[best] + 10.
    return float(cut)


def _hough_distances(xy):
    # components32 supplies points in lexicographic order. Limit only
    # voting work. Both TLS refinement passes use all measured points.
    sample = xy[::max(1,(len(xy)+511)//512)]
    origin = sample.mean(axis=0)
    delta = sample - origin
    radius = int(np.ceil(np.linalg.norm(delta,axis=1).max()/BAND_MM))+2
    if radius > 512:
        return None
    width = 2*radius+1
    bins = np.rint(delta @ _HOUGH / BAND_MM).astype(int) + radius
    bins += width*np.arange(len(_THETA))
    hist = np.bincount(bins.ravel(), minlength=width*len(_THETA)).reshape(-1,width)
    score = hist[:,:-2] + 2*hist[:,1:-1] + hist[:,2:]
    # Vote both directions on the same observations before assigning points.
    models = []
    for _ in range(2):
        a, b = np.unravel_index(np.argmax(score),score.shape)
        normal = _HOUGH[:,a]
        offset = (b+1-radius)*BAND_MM
        projection = delta @ normal
        near = projection[np.abs(projection-offset) <= 1.5*BAND_MM]
        if not len(near):
            return None
        models.append((normal,float(np.median(near))))
        score[abs(normal @ _HOUGH) > .55] = 0
    return np.column_stack([np.abs((xy-origin) @ n-d) for n,d in models])


def _hough_corner(group, frame, dist=None, *, layered=False):
    if len(group) < 2*MIN_SUPPORT or np.ptp(group[:,3]) < MIN_RISE_MM:
        return None
    xyz = group[:,:3] @ frame
    xy = xyz[:,:2]
    if np.linalg.norm(np.ptp(xy,axis=0)) < MIN_SPAN_MM:
        return None
    if dist is None:
        dist = _hough_distances(xy)
    if dist is None:
        return None
    # At the sensor's millimetre resolution, assign ties to the stronger peak.
    side = dist[:,1] + 1. <= dist[:,0]
    # Both first-pass seed sets are mandatory before either side can fit.
    if np.count_nonzero(side & (dist[:,1] <= 1.5*BAND_MM)) < MIN_SUPPORT:
        return None
    used = np.zeros(len(group),bool)
    faces = []
    for j in (0,1):
        ids = np.flatnonzero(side == j)
        seed = dist[ids,j] <= 1.5*BAND_MM
        fit = _refine42(xyz[ids], frame, seed, .25, CORNER_SPAN_MM, layered=layered)
        if fit is None:
            return None
        take, model = fit
        used[ids[take]] = True
        faces.append((group[ids[take]], model))
    if _verified_corner(faces, len(group), frame):
        return faces, group[~used]
    return None


def surfaces42(group, frame, *, review=False):
    """Height-layered Hough fit, retaining the ordinary fit for unsplit scenes."""
    cut = _height_cut(group, review)
    if cut is not None:
        lower = group[:,3] < cut
        for mask in (lower, ~lower):
            pair = _hough_corner(group[mask], frame, layered=review)
            if pair is not None:
                faces, rest = pair
                for _,model in faces:
                    model["layer_cut_mm63"] = cut
                    model["layer_side63"] = "LOWER" if mask is lower else "UPPER"
                return faces, np.concatenate((rest,group[~mask]))
    return _ordinary_surfaces42(group,frame,review=review)


def _ordinary_surfaces42(group, frame, *, review=False):
    """Prefer a verified corner. Separate horizontal clutter before a second try."""
    if len(group) < MIN_SUPPORT or np.ptp(group[:,3]) < MIN_RISE_MM:
        return [], group
    xyz = group[:,:3] @ frame
    if np.linalg.norm(np.ptp(xyz[:,:2],axis=0)) < MIN_SPAN_MM:
        return [], group
    dist = _hough_distances(xyz[:,:2])
    if dist is None:
        return [], group
    # Range segmentation can already have separated the height layers.
    corner = _hough_corner(group, frame, dist, layered=review)
    if corner is not None:
        return corner
    wall = _refine42(xyz, frame, dist[:,0] <= 1.5 * BAND_MM, .5, MIN_SPAN_MM)
    faces, rest = [], group
    if wall is not None:
        mask, model = wall
        faces, rest = [(group[mask],model)],group[~mask]
    if len(group) < 2 * MIN_SUPPORT or len(rest) < MIN_SUPPORT:
        return faces, rest
    # A shelf attached to a corner can outvote either face in a single global
    # vote. Restrict the retry to columns with measured vertical structure.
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
    # Judge the two faces on upright evidence. An attached horizontal
    # surface can have more returns than both walls combined.
    if n < 2 * MIN_SUPPORT:
        return faces, rest
    vertical = group[upright] if n != len(group) else group
    proposal = _hough_corner(vertical, frame) if n != len(group) else None
    if proposal is None:
        active = np.flatnonzero(high - low >= 120.)
        if len(active) < 10 or len(active) > 2048:
            return faces, rest
        proposal = _spatial_corner(vertical, frame, xyz[upright], k[upright], active)
        if proposal is None:
            return faces, rest
    pair, residual = proposal
    if n - len(residual) < max(.65 * n, len(group) - len(rest)):
        return faces, rest
    # Return all non-wall points for independent connectivity and persistence.
    for _, model in pair:
        model["vertical_retry63"] = True
    return pair, np.concatenate((residual, group[~upright]))


def _joint_corner(group, frame, first, second):
    """Reassign shared observations once, then recheck both disjoint fits."""
    models = first, second
    normals = np.asarray([m["normal_xyz"] for m in models])
    if abs(normals[0] @ normals[1]) > .5:
        return None
    errors = np.abs(group[:, :3] @ normals.T - [m["offset_mm"] for m in models])
    # A corner observation belongs to at most one face. Off-plane points,
    # including posts joined to the wall, remain available for clustering.
    side = errors[:, 1] < errors[:, 0]
    used = np.zeros(len(group), bool)
    faces = []
    for j in (0, 1):
        ids = np.flatnonzero((side == j) & (errors[:, j] <= BAND_MM + .01))
        fit = fit42(group[ids], frame, min_span=CORNER_SPAN_MM)
        if fit is None:
            return None
        take, model = fit
        model["joint_refit63"] = True
        selected = ids[take]
        used[selected] = True
        faces.append((group[selected], model))
    return faces, group[~used]


def _verified_corner(faces, size, frame):
    (one, a), (two, b) = faces
    spans = a["span_mm"], b["span_mm"]
    if len(one) + len(two) < .65 * size or max(spans) < MIN_SPAN_MM:
        return False
    normals = np.array([a["normal_xyz"], b["normal_xyz"]]) @ frame[:, :2]
    max_dot = .5 if min(spans) >= MIN_SPAN_MM else np.sin(np.deg2rad(15))
    if abs(normals[0] @ normals[1]) > max_dot:
        return False
    # Two disjoint heights can intersect in XY without sharing an edge.
    z1, z2 = one[:,:3] @ frame[:,2], two[:,:3] @ frame[:,2]
    lo1,hi1 = np.percentile(z1,[5,95])
    lo2,hi2 = np.percentile(z2,[5,95])
    if min(hi1,hi2) <= max(lo1,lo2):
        return False
    corner = np.linalg.solve(normals, [a["offset_mm"], b["offset_mm"]])
    if any(np.linalg.norm(points[:, :3] @ frame[:, :2] - corner, axis=1).min() > 80.
           for points, _ in faces):
        return False
    # Track a point along each observed arm from the intersection. A
    # changing far endpoint no longer moves the association point.
    for (points, model), normal in zip(faces, normals):
        tangent = np.array([-normal[1], normal[0]])
        local = points[:,:3] @ frame
        if np.median((local[:,:2] - corner) @ tangent) < 0:
            tangent = -tangent
        key = frame @ np.r_[corner + 140.*tangent, np.median(local[:,2])]
        model["anchor_xy_mm63"] = key[:2].round(1).tolist()
    return True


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



def near_bounds64(points, local, inverse, promote):
    """Outward 10 mm envelope for supported near-field non-wall returns.

    No extrapolation to empty cells. A single sparse hit, drop, compact
    pole or mixed cell retains the full 50 mm raster envelope.
    """
    n = len(local)
    near = (promote & (abs(local[:,0])<=24) & (abs(local[:,1])<=16)
            & (np.bincount(inverse,minlength=n)>=4))
    if not near.any():
        return []
    low = np.full((n,2),np.inf)
    high = -low
    np.minimum.at(low,inverse,points[:,:2])
    np.maximum.at(high,inverse,points[:,:2])
    start = local*50-25
    # Include quantization error and the same allowance as measured planes.
    lo = np.maximum(start, start+10*np.floor((low-start-BAND_MM-1)/10))
    hi = np.minimum(start+50, start+10*np.ceil((high-start+BAND_MM+1)/10))
    near &= ((hi-lo)<50).any(axis=1)
    return np.column_stack((local[near],lo[near],hi[near])).astype(int).tolist()


def lookup42(audit):
    # When another obstacle or a drop shares a cell, keep the full cell.
    boxes={}
    coarse=set(map(tuple,audit.get("range64",{}).get("edge_cells",())))
    fine={}
    for g in audit.get("clusters",()):
        if g["decision"]!="CONFIRMED":
            continue
        if g.get("soft"):
            continue
        if g.get("kind42")!="WALL":
            measured = {(i,j):(x,y,u,v) for i,j,x,y,u,v in g.get("near_bounds64",())}
            for cell in map(tuple,g["cells"]):
                if cell in fine or cell not in measured:
                    coarse.add(cell)
                else:
                    fine[cell] = measured[cell]
            continue
        for i,j,x,y,u,v in g["bounds42"]:
            key=i,j
            if key in boxes:
                a,b,c,d=boxes[key]
                x,y,u,v=min(a,x),min(b,y),max(c,u),max(d,v)
            boxes[key]=x,y,u,v
    coarse.update(fine.keys() & boxes.keys())
    boxes.update(fine)
    return {k:v for k,v in boxes.items() if k not in coarse}
