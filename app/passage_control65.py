"""Short-lived odometry waypoints. No actuator state or motion authorization."""
from dataclasses import replace
import math
import numpy as np

from grid50 import D, L, PASSAGE, rot, wrap
from passage65 import openings
from passage_plan65 import clearance, connect, live_cells, remaining, tail_radius


class PassageController:
    def __init__(self):
        self.reset()

    def reset(self):
        self.world = None
        self.approach = False

    def guide(self, s, pose, person, output):
        live = None
        if self.world is None:
            gaps = openings(s,person)
            if not gaps:
                return None
            live = live_cells(s)
            for gap in gaps:
                output["passage65"] = dict(state="PASSAGE_DETECTED",
                    center_m=s.relative(gap.center).round(3).tolist(),
                    width_m=round(gap.width,3), depth_m=round(gap.depth,3),
                    heading_rad=round(wrap(gap.angle-s.yaw),4))
                plan = connect(s,gap,person,live)
                if plan is not None:
                    self.world = replace(plan,points=plan.points @ s.R.T + pose[:2])
                    self.approach = True
                    break
            else:
                return None
        plan = replace(self.world,points=(self.world.points-pose[:2]) @ s.R)
        entry, center, exit_point = plan.points
        normal = rot(plan.normal)[:,0]
        axis = rot(plan.heading)[:,0]
        info = output["passage65"] = dict(
            width_m=round(plan.width,3), depth_m=round(plan.depth,3),
            waypoints_m=s.relative(plan.points).round(3).tolist(),
            heading_rad=round(wrap(plan.heading-s.yaw),4))
        # Account for the trailing corner, including the current yaw error.
        tail = -float(center @ normal) - plan.depth - tail_radius(s.yaw-plan.normal)
        info["tail_clear_m"] = round(tail,3)
        if tail >= 0:
            info.update(state="PASSAGE_EXIT")
            self.reset()
            return None
        self.approach = self.approach and float(entry @ axis) > .06 and np.linalg.norm(entry) > .08
        if ((person-center) @ normal <= 0 or person @ axis <= 0
                or (self.approach and abs((person-center) @ rot(plan.normal)[:,1]) >
                    plan.width*.5 + max(.45,float((person-center) @ normal)*2.))):
            self.reset()
            info.update(state="NORMAL_FOLLOW",reason="TARGET_CHANGED")
            return None
        if live is None:
            live = live_cells(s)
        # The forward probe can reach beyond the alignment point and hit a
        # jamb. Once a complete line through the throat fits from here,
        # cut the corner of the waypoint path, never the obstacle itself.
        if self.approach and np.linalg.norm(entry) < .56:
            angle = math.atan2(center[1],center[0])
            delta = wrap(angle-plan.normal)
            if abs(delta) < .72:
                direction = rot(angle)[:,0]
                reach = (plan.depth+tail_radius(delta)+.035)/math.cos(delta)
                end = center + reach*direction
                direct = replace(plan,points=np.array([np.zeros(2),center,end]),heading=angle)
                # Do not replace a valid alignment line with a marginal
                # shortcut that a single raster shift could invalidate.
                prefer = max(PASSAGE,min(plan.width-.04,PASSAGE+2*D))
                if clearance(s,remaining(s,direct,False),live) >= prefer:
                    self.world = replace(direct,points=direct.points @ s.R.T + pose[:2])
                    plan, axis, exit_point = direct,direction,end
                    self.approach = False
                    info.update(waypoints_m=s.relative(direct.points).round(3).tolist(),
                                heading_rad=round(wrap(angle-s.yaw),4))
        path = remaining(s,plan,self.approach)
        if clearance(s,path,live) < PASSAGE:
            self.reset()
            info.update(state="PASSAGE_RECOVERY",reason="ROUTE_CHANGED")
            return None
        info.update(state="PASSAGE_ALIGN" if self.approach or center @ normal > L
                    else "PASSAGE_CROSSING")
        if self.approach:
            look = entry
        else:
            # Look along the centre line, not at a person who has already turned.
            look = center + axis*(min(.55,float(exit_point @ axis))-center @ axis)
        return wrap(math.atan2(look[1],look[0])-s.yaw), live


def steering(error, previous, travel=.56):
    """Pure-pursuit curvature and nearby alternatives, in order of preference."""
    k = round(float(np.clip(2.*math.sin(error)/travel,-1.6,1.6)),3)
    prior = float(previous[1]/previous[0]) if previous[0] > .04 else 0.
    return list(dict.fromkeys((k, .5*k, 0., prior)))
