"""Same-track box deformation. No predicted masks, stale depth or fallback to ID alone."""
from identity40 import assess as original
from identity43 import overlap
from scene55 import box_ok, cos, separated


def coverage(a, b):
    """Fraction of each box covered by the intersection, taking the smaller fraction."""
    def area(q):
        return (q[2]-q[0])*(q[3]-q[1])
    w = max(0, min(a[2], b[2])-max(a[0], b[0]))
    h = max(0, min(a[3], b[3])-max(a[1], b[1]))
    return w*h/max(area(a), area(b))


def consistent(a, b):
    def inside(x, y):
        return (2*y[0] < x[0]+x[2] < 2*y[2] and 2*y[1] < x[1]+x[3] < 2*y[3])
    return inside(a,b) and inside(b,a)


def strong(r, current, cfg):
    """Require independent appearance and a spatially isolated, measured candidate."""
    _, _, _, tid, b = current
    rows = r['identity']['candidates']
    match = [p for p in rows if p['id']==tid]
    if len(match)!=1:
        return False
    p = match[0]
    if (p.get('gate')!='ELIGIBLE' or tuple(p['box'])!=b
            or not all(cos(p.get(k)) for k in ('anchor_cos','recent_cos','combined_cos'))
            or p['recent_cos'] < cfg['recover_min_cos']
            or p['combined_cos'] < cfg['same_id_min_cos']
            or abs(.45*p['anchor_cos']+.55*p['recent_cos']-p['combined_cos']) > .0001):
        return False
    if any(not cos(q.get('combined_cos')) or p['combined_cos']-q['combined_cos'] < cfg['recover_margin']
           for q in rows if q['id']!=tid):
        return False
    raw = (r.get('overlap_review') or {}).get('raw', [])
    if r['detector_count']==1:
        return not raw and len(rows)==1
    if (len(raw)!=r['detector_count'] or len(rows)>len(raw)
            or sum(q.get('track_id')==tid for q in raw)!=1):
        return False
    return all(box_ok(d.get('box')) and
               (tuple(d['box'])==b if d.get('track_id')==tid else separated(b,d['box']))
               for d in raw)


def assess(last, current, r, cfg, pending=None):
    ident = r['identity']
    rows = ident['candidates']
    result = original(last, current, rows, cfg)
    if current is None:
        return result
    tid, b = current[3:]
    if pending is not None and ident['previous_state']=='LOST':
        # Only one isolated geometric outlier with strong appearance is eligible.
        # The current measurement must match the last *accepted* box directly.
        trusted, suspect = pending
        if (trusted[0]==current[0]==suspect[0] and trusted[3]==tid==suspect[3]
                and current[1]==suspect[1]+1==trusted[1]+2
                and .04 <= current[2]-suspect[2] <= .165
                and .08 <= current[2]-trusted[2] <= .22
                and overlap(trusted[4],b)>=.65 and strong(r,current,cfg)):
            result.update(reason='RETURN_TO_TRUSTED_BOX',track=tid,return41=True,
                          trusted_iou=round(overlap(trusted[4],b),6))
        return result
    if (result['reason']!='BOX_JUMP' or ident['previous_state']!='TRACK'
            or not consistent(last[4],b) or not strong(r,current,cfg)):
        return result
    # Keep the original R1 route when initial and combined scores already pass.
    p = next(q for q in rows if q['id']==tid)
    if p['anchor_cos']>=cfg['same_id_min_cos']:
        return result
    fraction = coverage(last[4],b)
    result['coverage41'] = round(fraction,6)
    if fraction >= .65:
        result.update(reason='BOX_SHAPE',linked=True,continuation=True,track=tid,
                      weak_initial=True,shape41=True)
    else:
        result['check_next41']=True
    return result
