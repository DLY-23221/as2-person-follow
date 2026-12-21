"""Check an unknown trailing strip against the original standing footprint."""
import numpy as np
from sweep16 import trajectory
from support24 import leading


def within_stance(env, cfg, label, verdict, dist, twist, command):
    gap = verdict.get("missing31") or {}
    support = env.diag.get("support21") or {}
    corridor = support.get("corridor24")
    if (not corridor or not env.diag.get("registered")
            or label not in ("command","transition","measured")
            or verdict["status"] != "UNKNOWN_GROUND" or verdict["hits"]
            or gap.get("largest_missing_edge_x_m",1) > 0
            or gap.get("largest_missing_map_x_m",1) > 0
            or command[0] <= 0 or command[1] != 0 or twist[0] <= 0):
        return False
    dx,dy,da = corridor["offset"]
    u,v,w = twist
    if not np.isfinite([dx,dy,da,u,v,w]).all():
        return False
    # Use the full body rear half. The collision box including margin was
    # already tested. No new cell is marked observed or stored in the map.
    poses,_,_ = trajectory(twist,cfg)
    x,y,a = poses.T
    X = dx + np.cos(da)*x - np.sin(da)*y
    Y = dy + np.sin(da)*x + np.cos(da)*y
    c,s = np.cos(da+a),np.sin(da+a)
    L,B = cfg.half_length,cfg.half_width
    # Componentwise maximum deviation from linear interpolation of a rigid corner.
    dt = (cfg.latency + .5*max(np.hypot(u,v)/cfg.decel,abs(w)/cfg.yaw_decel))/(len(poses)-1)
    error = (abs(w)*np.hypot(u,v)+w*w*np.hypot(L,B))*dt*dt/8
    lateral = np.max(np.maximum(abs(Y),abs(Y-L*s))+B*abs(c))+error
    rear = np.max(-X+np.maximum(0,L*c)+B*abs(s))+error
    front = np.max(X+np.maximum(0,-L*c)+B*abs(s))+error
    verdict["stance39"] = dict(max_side_m=round(float(lateral),6),
                               max_rear_m=round(float(rear),6),max_front_m=round(float(front),6))
    if lateral > cfg.sweep_half_width or max(rear,front) > L+cfg.clearance:
        return False
    return leading(cfg, poses, dist, {}, label)
