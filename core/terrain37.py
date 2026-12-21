"""Observed rear support in odometry coordinates. Never marks a hazard as clear."""
import numpy as np
from path6 import CELL, MID, N, field

# Keep the original slow-approach history horizon even when the speed cap changes.
HISTORY_S = 14.4
MAX_AGE_S = 90.0
MAX_TRAVEL_M = 1.20
R = 24
LOCAL = np.s_[MID-R:MID+R+1, MID-R:MID+R+1]


class RearMap:
    """Two independent actual scans. No inferred cell is ever an input."""
    def __init__(self):
        self.origin = None
        self.last = None
        self.scan = None
        self.travel = 0.0
        self.times = np.full((2, 129, 129), -np.inf)
        self.travel_at = np.full_like(self.times, -np.inf)

    def update(self, env, pose, t):
        # Separate a stationary pause from translational odometry drift.
        stamp = env.diag.get("scan_ns")
        if stamp is not None and self.scan is not None and stamp <= self.scan:
            self.__init__()
            return None
        if self.last is not None:
            delta = np.linalg.norm(pose[:2] - self.last[:2])
            if delta > 0.055 or not 0 < t - self.t <= 0.165:
                self.__init__()
            else:
                self.travel += delta
        self.t, self.last, self.scan = t, pose.copy(), stamp
        center = np.rint(pose[:2] / CELL).astype(int)
        if self.origin is None or max(abs(center - self.origin)) > 32:
            if self.origin is not None:
                delta = self.origin - center
                if max(abs(delta)) >= 129:
                    self.times.fill(-np.inf)
                    self.travel_at.fill(-np.inf)
                else:
                    self.times = np.roll(self.times, delta, axis=(1, 2))
                    self.travel_at = np.roll(self.travel_at, delta, axis=(1,2))
                    for k, n in enumerate(delta):
                        if n:
                            s = slice(0, n) if n > 0 else slice(n, None)
                            np.moveaxis(self.travel_at, k + 1, 0)[s] = -np.inf
                            np.moveaxis(self.times, k + 1, 0)[s] = -np.inf
            self.origin = center
        c, s = np.cos(pose[2]), np.sin(pose[2])
        rot = np.array([[c, -s], [s, c]])
        shift = pose[:2] / CELL - self.origin + 64
        def cells(mask):
            return np.rint((np.argwhere(mask[LOCAL]) - R) @ rot.T + shift).astype(int).T
        hazard = env.down | env.weak | env.occupied
        # A 24-cell diagonal can reach 34. Keep samples within table bounds.
        i,j = cells(env.floor & ~hazard)
        ok = (i >= 0) & (j >= 0) & (i < 129) & (j < 129)
        i,j = i[ok],j[ok]
        self.travel_at[1,i,j] = self.travel_at[0,i,j]
        self.travel_at[0,i,j] = self.travel
        self.times[1,i,j] = self.times[0,i,j]
        self.times[0,i,j] = t
        if hazard.any():
            a,b = cells(hazard)
            for u in (-1,0,1):
                for v in (-1,0,1):
                    self.times[:,(a+u).clip(0,128),(b+v).clip(0,128)] = -np.inf
        return self, rot, shift, t

    def distances(self, rot, shift, t):
        if self.last is None or t != self.t:
            return None
        both = (self.times[1] >= t - MAX_AGE_S) & (self.times[0] <= t) & (self.travel_at[1] >= self.travel - MAX_TRAVEL_M)
        local = (np.argwhere(both) - shift) @ rot
        i,j = np.rint(local).astype(int).T
        ok = (i >= -13) & (i <= 0) & (abs(j) <= 10)
        if not ok.any():
            return None
        grid = np.zeros((N,N),bool)
        grid[i[ok]+MID,j[ok]+MID] = True
        return field(grid)


def review(env, cfg, label, verdict, dist, twist=None):
    from sweep16 import check_ground, trajectory
    gap = verdict.get("missing31")
    sample = getattr(env, "rear37", None)
    if (sample is None or label == "front_clearance" or verdict["status"] != "UNKNOWN_GROUND"
        or verdict["hits"] or not gap or gap["largest_missing_edge_x_m"] > 0
        or gap["largest_missing_map_x_m"] > 0 or env.diag.get("pose_model") not in ("ODOM_DELTA_ASSUMED", "INTEGRATED_BODY_VELOCITY_ASSUMED")
        or not env.diag.get("registered")):
        return False
    roi = np.s_[MID-13:MID+3,MID-10:MID+11]
    if env.weak[roi].any() or env.down[roi].any():
        return False
    mem,rot,shift,t = sample
    rear = mem.distances(rot,shift,t)
    if rear is None:
        return False
    # Repeat the exact short sweep, without rounding the trajectory for logging.
    twist = verdict["twist"] if twist is None else twist
    poses, _, _ = trajectory(twist, cfg)
    return check_ground(dist, poses, twist, cfg, rear=rear)
