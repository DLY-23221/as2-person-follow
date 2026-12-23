"""Shadow planner. No DDS, Unitree SDK, authorization state, or actuator output."""

from collections import deque
from typing import NamedTuple
import math, time
import numpy as np
import cv2
from grid50 import (
    Map,
    Observations,
    Target,
    wrap,
    rot,
    D,
    M,
    distances,
    inside,
    scatter,
)
from lattice50 import (
    delayed_entry,
    target_visible,
    search,
    guidance,
    cspace,
    dense,
    smooth,
    sweep,
    sight,
)
from sweep16 import trajectory
from grid50 import PASSAGE, L, B
from lattice50 import corridor56, early56
from passage_control65 import PassageController, steering
from pivot61 import free
from tune63 import NEAR_V_MPS, HEAD_CUT_RAD, DRIVE_W_RAD_S, PIVOT_W_RAD_S
from tune63 import follow_speed, detour_cap
from tune63 import REVERSE_DISTANCE, reverse_vx, reverse_reach
from tune63 import MOVE_INTERVAL_S, YAW_ACCEL, WIDE_DETOUR_YAW_ACCEL
from limits6 import horizon46
from follow17 import LIMIT as DRIVE_LIMIT


def gentler_turn(requested, previous, clear):
    """Only continue a shallower turn in the same direction on the current scan."""
    if (previous * requested > 0 and .001 <= abs(previous) < abs(requested)
            and clear(previous)):
        return previous
    return 0.


def rollout(s, v, w, probe=0.0):
    poses = trajectory((v, 0, w), travel=probe)[0]
    poses[:, :2] = poses[:, :2] @ rot(s.yaw).T
    poses[:, 2] += s.yaw
    return poses


def ring(s, pts):
    return np.round(s.relative(pts), 3).tolist()


def extract(s, p):
    return np.asarray(p[:, :2]) if len(p) else np.empty((0, 2))


def resample(p):
    return p if len(p) <= 80 else p[np.linspace(0, len(p) - 1, 80).astype(int)]


def direct_clear(scene, goal):
    angle = scene.yaw + wrap(math.atan2(goal[1], goal[0]) - scene.yaw)
    poses = np.array([[0, 0, scene.yaw], [0, 0, angle], [*goal, angle]])
    return sweep(scene, dense(poses)) == "CLEAR"


# Rank curvatures by the swept rectangle, including the trailing corners.
# The templates are for scoring only. Check the exact command again below.
CURVES64 = np.arange(-16, 17) * .10


def passage_templates():
    travel = np.linspace(0., .56, 17)[None, :]
    yaw = np.clip(CURVES64[:, None] * travel, -.55, .55)
    bend = np.minimum(travel, .55 / np.maximum(abs(CURVES64[:, None]), 1e-6))
    scale = np.sinc(yaw/(2*np.pi)) * bend
    x = scale * np.cos(.5*yaw) + (travel-bend)*np.cos(yaw)
    y = scale * np.sin(.5*yaw) + (travel-bend)*np.sin(yaw)
    return x, y, yaw, np.cos(yaw), np.sin(yaw)


PASSAGE64 = passage_templates()


def passage_curves(s, person, previous):
    """Protect staggered door edges and the last corner beside the tail."""
    body = s.relative(s.hits)
    nearby = body[(abs(body[:, 0]) < 1.08) & (abs(body[:, 1]) < .85)]
    sides = nearby[(nearby[:, 0] >= -.40) & (nearby[:, 0] <= .95)
                   & (abs(nearby[:, 1]) <= .48)]
    opposing = (sides[:, 1] >= B).any() and (sides[:, 1] <= -B).any()
    # One side often disappears first. Do not immediately cut back toward
    # the person while the other corner is still beside the body.
    flank = (sides[:, 0] <= L+D) & (abs(sides[:, 1]) >= B) & (abs(sides[:, 1]) <= .34)
    if not opposing and not flank.any():
        return ()
    x, y, yaw, c, sn = PASSAGE64
    # Project occupied map squares on both body axes. Ignore the common
    # initial pose in the ranking so we can steer away from a close edge.
    clearance = np.full(x.shape, .16)
    sources = [(nearby, s.yaw)]
    if hasattr(s, "occupied63"):
        from path6 import MID
        live = np.argwhere(s.occupied63[MID-10:MID+22, MID-17:MID+18])
        sources.append(((live - [10,17])*D, 0.))
    for points, angle in sources:
        pad = .5*D*(abs(np.cos(angle+yaw))+abs(np.sin(angle+yaw))) + .009
        for start in range(0, len(points), 64):
            u, v = points[start:start+64].T
            dx, dy = u-x[...,None], v-y[...,None]
            along = abs(c[...,None]*dx + sn[...,None]*dy) - L
            across = abs(c[...,None]*dy - sn[...,None]*dx) - B
            clearance = np.minimum(clearance, np.maximum(along, across).min(axis=2)-pad)
    worst = clearance[:,1:].min(axis=1)
    bearing = wrap(math.atan2(person[1], person[0])-s.yaw)
    deviation = abs(yaw[:,-1]-bearing)
    prior = previous[1]/previous[0] if previous[0] > .04 else 0.
    merit = (worst + .5*clearance[:,1:].mean(axis=1) - .05*deviation
             - .012*abs(CURVES64-prior) - .008*abs(CURVES64))
    valid = (worst >= 0.) & (deviation <= .85)
    return [(float(CURVES64[i]), round(float(worst[i]),4))
            for i in np.argsort(-merit) if valid[i]][:4]


def door_line(s, person, *, retreat=False):
    """Find a pivot and a straight exit between staggered jambs.

    With a failed rear query, also preview a reoriented 20 cm withdrawal.
    A preview only selects a heading. It cannot certify the actual reverse.
    """
    from path6 import MID
    from pivot61 import free
    from trail58 import Trail

    body = s.relative(s.hits)
    nearby = body[(abs(body[:,0]) < 1.25) & (abs(body[:,1]) < 1.25)]
    bearing = wrap(math.atan2(person[1],person[0])-s.yaw)
    # After a diagonal withdrawal both jambs can be on the same side
    # of the nose. Look for the opening along the target direction too.
    def jambs(aligned):
        sides = aligned[(aligned[:,0] >= -.4) & (aligned[:,0] <= 1.05)
                        & (abs(aligned[:,1]) <= .65)]
        return (sides[:,1] >= B).any() and (sides[:,1] <= -B).any()

    if not (jambs(nearby) or jambs(nearby @ rot(bearing))):
        return None
    live = (np.argwhere(s.occupied63 | s.warning63)-MID)*D
    live = live[(abs(live) < 1.25).all(axis=1)]
    if retreat:
        history = np.argwhere(s.history63[MID-17:MID+18,MID-17:MID+18]) - 17
        if not len(history):
            return None
        turns = [sign*a for a in (.48,.66,.82,.94,1.)
                 for sign in (1.,-1.) if abs(bearing-sign*a) < .72]
    else:
        turns = [0.]

    # Test the union of translated body rectangles along each straight.
    # Refine heading without snapping the initial pose to the 22.5 degree lattice.
    angles = np.arange(-200,201)*.005
    angles = angles[abs(angles-bearing) < .65]
    if not len(angles):
        return None
    c, sn = np.cos(angles)[:,None], np.sin(angles)[:,None]
    best = None
    best_margin = 0.
    for turn in turns:
        axis = rot(turn)[:,0]
        origin = -REVERSE_DISTANCE * axis if retreat else np.zeros(2)
        probe = REVERSE_DISTANCE + .02
        if retreat:
            audit = {}
            if not Trail.coverage(dict(rear=history @ rot(turn)), audit) or audit["required_m"] < probe:
                continue
        margin = np.full(len(angles), .12)
        for points, offset in ((nearby,s.yaw),(live,0.)):
            if not len(points):
                continue
            x,y = (points-origin).T
            pad = .009 + .5*D*(abs(np.cos(angles+offset))+abs(np.sin(angles+offset)))
            along = abs(c*x+sn*y-.28) - (.28+L)
            across = abs(c*y-sn*x) - B
            margin = np.minimum(margin, np.maximum(along,across).min(axis=1)-pad)
        for k in np.argsort(-margin+.005*abs(angles-bearing))[:4]:
            if margin[k] <= best_margin:
                continue
            heading = float(angles[k])
            if not retreat and abs(heading) < .005:
                continue
            end = origin + .56*rot(heading)[:,0]
            nodes = [[0.,0.,0.]]
            if retreat:
                nodes += [[0.,0.,turn], [*(-probe*axis),turn], [*origin,turn]]
            nodes += [[*origin,heading],[*end,heading]]
            path = dense(np.array(nodes))
            if not free(live,path,.009):
                continue
            path[:,:2] = path[:,:2] @ rot(s.yaw).T
            path[:,2] += s.yaw
            if (sweep(s,path) == "CLEAR" and corridor56(s,path) >= PASSAGE
                    and target_visible(s,path[-1,:2],person)
                    and np.linalg.norm(path[-1,:2]-person) < np.linalg.norm(person)-.20):
                best = (turn if retreat else heading), heading
                best_margin = margin[k]
                # Prefer a shorter turn once there is a centimetre of
                # additional room. Otherwise compare all feasible headings.
                if not retreat or best_margin >= .01:
                    return best
                break
    return best


class Retreat(NamedTuple):
    origin: np.ndarray
    direction: np.ndarray
    length: float
    started: float
    trigger: str
    seq: int
    retry_of: int | None = None


class Local:
    def __init__(self, front=0.50, vmax=0.30):
        self.gap = 0.36 + front
        self.vmax = min(vmax, 0.90)
        self.route = None
        self.goal = None
        self.time = -np.inf
        self.prev = np.zeros(2)
        self.last = None
        self.progress = deque()
        self.reverse_samples = deque(maxlen=3)
        self.close = False
        self.back = None
        self.alt = None
        self.stuck = False
        self.spent60 = None
        self.bias62 = 0
        self.bearing62 = None
        self.door_turn = None
        self.door_entry = False
        self.passage = PassageController()

    def cancel(self):
        self.passage.reset()
        self.door_turn = None
        self.door_entry = False
        self.prev[:] = 0
        self.route = None
        self.progress.clear()
        self.reverse_samples.clear()
        self.back = None
        self.spent60 = None
        self.alt = None
        self.stuck = False
        self.close = False
        self.bearing62 = None

    def isolated_sway(self, t, applied, relative, twist, dist, lateral, excess, limits):
        """Filter only the leg deviation forecast. Physical sweeps use raw twist."""
        history = self.reverse_samples
        if applied is None or not math.isfinite(applied) or applied >= 0:
            history.clear()
            return None
        if history and not .035 <= t - history[-1][0] <= .16:
            history.clear()
        # Both velocity and odometry must refer to the original leg axes.
        pos = np.array([-dist, -lateral])
        velocity = rot(relative) @ twist[:2]
        history.append((t, pos, velocity, excess))
        if not excess or len(history) < 3 or history[-2][3]:
            return None
        observed = (pos - history[0][1]) / (t - history[0][0])
        typical = np.median([item[2] for item in history], axis=0)
        # Keep the full latency for both trends. Even an isolated peak must
        # fit one planning interval plus deceleration within the leg limits.
        for v, latency in ((observed, limits.latency), (typical, limits.latency),
                           (velocity, max(.10, t - history[-2][0]))):
            stop = latency + .5 * max(np.linalg.norm(v) / limits.decel,
                                      abs(twist[2]) / limits.yaw_decel)
            x, y = pos + v * stop
            if x > .035 or abs(y) > .05:
                return None
        return dict(odom_mps=observed.tolist(), median_mps=typical.tolist())

    def decide(
        self, s, p, t, person, v, history, twist, *,
        applied_forward=None, try_pivot=None, check_rear=None, seq=None, departing=0.,
        range_agrees=True,
    ):
        o = dict(
            mode="HOLD",
            cmd=[0.0, 0.0, 0.0],
            route=[],
            alternative=[],
            rear_seen=s.rear,
        )
        lost = person is None
        if not lost:
            o.update(person=ring(s, person), prediction=ring(s, person + v * .36),
                     trail=ring(s, history[::3]), velocity=ring(s, v))
        o["edges"] = ring(s, s.boundary())

        def wait(why, reset=False):
            if reset:
                self.cancel()
            self.prev[:] = 0.0
            o["mode"] = why
            return o

        def have_rear(back=None):
            if s.rear:
                return True
            s.rear = bool(check_rear and check_rear(back))
            o["rear_seen"] = s.rear
            return s.rear

        dt = 0.1 if self.last is None else min(0.2, max(0.02, t - self.last))
        self.last = t
        gap = None if lost else float(np.linalg.norm(person))
        self.close = not lost and bool(gap <= self.gap + (0.1 if self.close else 0.055))
        if self.close:
            self.cancel()
            self.close = True
            return wait("AT_DISTANCE")
        if not np.isfinite(twist).all():
            return wait("BAD_STATE", True)
        if self.back is not None:
            origin, axis, length, started = self.back[:4]
            delta = p[:2] - origin
            dist = float(delta @ axis)
            lateral = float(delta @ np.array([-axis[1], axis[0]]))
            if dist < -0.035 or abs(lateral) > 0.05:
                return wait("BACKUP_DEVIATION", True)
            if dist >= length - 0.005:
                realigned = getattr(self.back,"trigger",None) == "DOOR_REALIGNED"
                self.cancel()
                self.door_entry = realigned and not lost
                o["leg62"] = 1
                o["backed_m"] = round(dist, 4)
                if lost:
                    return wait("REPLAN_AFTER_BACKUP")
            elif self.spent60 is None and t - started > 5.5:
                return wait("REPLAN_AFTER_BACKUP", True)
        if self.back is not None and self.spent60 is not None:
            base = trajectory(twist, DRIVE_LIMIT)[0]
            relative = wrap(p[2] - math.atan2(-axis[1], -axis[0]))
            if abs(relative) > .10:
                return wait("BACKUP_DEVIATION", True)
            drift = base[:, :2] @ rot(relative).T
            forward_m = float(np.max(drift[:, 0] - dist))
            lateral_m = float(np.max(abs(lateral - drift[:, 1])))
            yaw_rad = float(np.max(abs(relative + base[:, 2])))
            excess = forward_m > .035 or lateral_m > .05
            sway = self.isolated_sway(t, applied_forward, relative, twist, dist,
                                      lateral, excess, DRIVE_LIMIT)
            if yaw_rad > .10 or (excess and sway is None):
                o["leg_seq"] = getattr(self.back, "seq", None)
                o["brake63"] = dict(
                    cause="FORWARD" if forward_m > .035 else "SIDE" if lateral_m > .05 else "YAW",
                    forward_m=forward_m, lateral_m=lateral_m, yaw_rad=yaw_rad)
                return wait("BACKUP_BRAKE")
            if sway:
                o["sway63"] = dict(sway, forward_m=forward_m, lateral_m=lateral_m)
            # Finish the selected leg before computing any new forward route.
            # Follow performs the current collision and braking checks.
            note = o["attempt60"] = dict(trigger=getattr(self.back, "trigger", "RETRACE"),
                                         phase="EXECUTE")
            if not have_rear(self.back):
                note["phase"] = "REAR_VETO"
                return wait("BACKUP_BLOCKED", True)
            if not getattr(s, "live60", s.rear):
                return wait("TARGET_UNCERTAIN", True)
            s.exit57 = True
            remaining = length - max(0., dist)
            vx = reverse_vx(remaining, getattr(s, "probe58", .22))
            self.prev[:] = [vx, 0.]
            o.update(mode="BACKUP", cmd=[vx, 0., 0.], width56_m=PASSAGE,
                     route=[[0., 0.], [-round(remaining, 3), 0.]],
                     remaining57=remaining, leg_seq=getattr(self.back, "seq", None))
            return o
        from recovery57 import linear_exit, straight, overlap_review, margin_recovery

        def door_pivot(delta, why):
            from recovery57 import yaw_path, assess
            from pivot61 import check
            path = yaw_path(s,delta)
            if (assess(s,path) != "CLEAR"
                    or check(s,delta,getattr(s,"live_grid62",{})) != "CLEAR"):
                return None
            speed = math.copysign(min(.30,max(.04,abs(delta)*1.5)),delta)
            self.route = self.alt = None
            self.prev[:] = [0.,speed]
            o.update(mode="PIVOT", cmd=[0.,0.,speed], route=ring(s,path[:,:2]),
                     yaw_path=np.round(path[:,2]-s.yaw,3).tolist(), recovery57=why,
                     width56_m=corridor56(s,path), heading_error=round(delta,4))
            return o

        def retreat60(trigger):
            note = o["attempt60"] = dict(trigger=trigger, phase="CHECK_REAR")
            if "passage65" in o:
                o["passage65"].update(state="PASSAGE_RECOVERY",reason=trigger)
            if getattr(s, "reverse_hold63", False):
                note["phase"] = "NO_REVERSE_FEEDBACK"
                return wait(trigger, True)
            if np.linalg.norm(twist) > 0.04:
                note["phase"] = "BRAKE"
                return wait("BRAKE_BEFORE_BACKUP")
            stuck_before = self.stuck
            if not have_rear():
                note["phase"] = "REAR_VETO"
                if (trigger in ("OVERLAP", "NO_ROUTE") and range_agrees
                        and risk == "CLEAR" and gap >= self.gap + .60
                        and getattr(s,"map_gap64",False) and s.live60):
                    option = door_line(s,person,retreat=True)
                    if option and door_pivot(option[0],"DOOR_REALIGN"):
                        delta, heading = option
                        self.door_turn = (p.copy(),delta,heading)
                        note.update(phase="ALIGN_REAR", preview_exit_rad=heading)
                        return o
                out = wait(trigger, True)
                self.stuck = stuck_before
                return out
            s.exit57 = True
            path = straight(s, -getattr(s, "probe58", 0.22))
            if not linear_exit(s, path, receding=True):
                s.exit57 = False
                note["phase"] = "SWEEP_VETO"
                out = wait(trigger, True)
                self.stuck = stuck_before
                return out
            length = min(REVERSE_DISTANCE, getattr(s, "trail_limit58", REVERSE_DISTANCE))
            retry = getattr(s, "retry63", None)
            if retry:
                # Include motion while stopping. Do not add a fresh 20 cm to
                # the original mapped endpoint when part of it was travelled.
                delta = np.asarray(retry["position"]) - p[:2]
                coast = float(delta @ rot(retry["heading"])[:, 0])
                length = min(length, retry["remaining"] - max(0., coast))
            if length < 0.05 or (not lost and gap <= self.gap + 0.10):
                note["phase"] = "SHORT_OR_CLOSE"
                return wait(trigger, True)
            note["distance"] = length
            o["alternative"] = [[0.0, 0.0], [-length, 0.0]]
            self.cancel()
            self.back = Retreat(p[:2].copy(), -rot(p[2])[:, 0], length, t, trigger, seq,
                                retry["leg"] if retry else None)
            self.spent60 = (p[:2].copy(), rot(p[2])[:, 0])
            note["phase"] = "READY"
            if getattr(s, "trail58", False):
                # Mark the start for diagnostics, but submit the first motion now.
                s.initial_exit63 = path
                if retry:
                    s.probe58 = reverse_reach(length, s.probe58)
                vx = reverse_vx(length, getattr(s, "probe58", .22))
                o.update(mode="PREPARE_BACKUP", cmd=[vx, 0., 0.], width56_m=PASSAGE,
                         route=o["alternative"], remaining57=length, leg_seq=seq)
                return o
            return wait("PREPARE_BACKUP")

        if lost:
            self.passage.reset()
            return retreat60("LOST_FRONT_BLOCKED")
        base = trajectory(twist)[0]
        base[:, :2] = base[:, :2] @ rot(s.yaw).T
        base[:, 2] += s.yaw
        risk = sweep(s, base, self.back is None, rear_ground=False)
        goal, cost = guidance(s, person, v, history, self.gap)
        o.update(goal=ring(s, goal), measured=risk)
        start = sweep(s, np.array([[0, 0, s.yaw]]))
        if self.door_turn is not None:
            origin, delta, heading = self.door_turn
            self.door_turn = None
            turned = wrap(p[2]-origin[2])
            remaining = delta-turned
            bearing = wrap(math.atan2(person[1],person[0])-s.yaw)
            if (s.live60 and range_agrees and gap >= self.gap+.60
                    and risk == start == "CLEAR" and not s.reverse_hold63
                    and np.linalg.norm(p[:2]-origin[:2]) < .14
                    and abs(wrap(bearing+turned-heading)) < .65):
                if abs(remaining) <= .035 or remaining*delta <= 0:
                    if np.linalg.norm(twist) > .04:
                        self.door_turn = (origin,delta,heading)
                        return wait("BRAKE_BEFORE_BACKUP")
                    # Never reuse predicted coverage to authorize translation.
                    return retreat60("DOOR_REALIGNED")
                if door_pivot(remaining,"DOOR_REALIGN"):
                    self.door_turn = (origin,delta,heading)
                    return o
        if start != "CLEAR":
            self.passage.reset()
            o["recovery57"] = overlap_review(s, person)
            # With the nose blocked, try the mapped exit first. A lateral
            # near miss alone must not trigger a rear-ground query.
            front = s.relative(s.hits)
            radius = .5 * D * (abs(math.cos(s.yaw)) + abs(math.sin(s.yaw)))
            nose = ((front[:, 0] >= L - D) & (front[:, 0] <= L + radius + .009)
                    & (abs(front[:, 1]) <= B)).any()
            attempted = bool(nose and getattr(s, "live60", False))
            if attempted:
                retreat60("START_OVERLAP")
                if o["mode"] in ("PREPARE_BACKUP", "BRAKE_BEFORE_BACKUP"):
                    return o
            if try_pivot is not None:
                o["mode"] = "START_OVERLAP"
                try_pivot(o)
                if o["mode"] in ("PIVOT", "PREPARE_SIDE", "SIDESTEP", "SIDE_REPLAN"):
                    self.cancel()
                    return o
            if attempted:
                return wait("START_OVERLAP", True)
            if getattr(s, "live60", False):
                hold = retreat60("START_OVERLAP")
                if hold is not None:
                    return hold
            else:
                choice = margin_recovery(s, person)
                if not choice:
                    return wait("START_OVERLAP", True)
                if self.back is None:
                    if np.linalg.norm(twist) > 0.04:
                        return wait("BRAKE_BEFORE_BACKUP")
                    length, tail = choice
                    self.cancel()
                    self.back = (p[:2].copy(), -rot(p[2])[:, 0], length, t)
                    o["alternative"] = ring(s, tail[:, :2])
                    return wait("PREPARE_BACKUP")
        # Store progress in odometry coordinates, independent of a moving goal.
        # Counterfactual recommendations are not execution feedback.
        if applied_forward is None:
            if not self.stuck or t - getattr(self, "stall_time", 0) > 2.0:
                self.stuck = False
        if applied_forward is not None and applied_forward > 0.04:
            self.progress.append((t, p[:2].copy()))
            while self.progress and t - self.progress[0][0] > 1.8:
                self.progress.popleft()
            if (
                self.progress
                and t - self.progress[0][0] >= 1.5
                and np.linalg.norm(p[:2] - self.progress[0][1]) < 0.035
            ):
                self.stuck = True
                self.stall_time = t
                o["stall57"] = True
                self.route = None
                self.progress.clear()
        else:
            self.progress.clear()
        if self.back is not None:
            remaining = self.back[2] - max(0, dist)
            vx = reverse_vx(remaining, getattr(s, "probe58", .22))
            if not getattr(s, "exit57", False) and (
                sweep(s, rollout(s, vx, 0, max(0.08, remaining)), True) != "CLEAR"
                or risk != "CLEAR"
            ):
                return wait("BACKUP_BLOCKED", True)
            o["route"] = [[0.0, 0.0], [-round(remaining, 3), 0.0]]
            self.prev[:] = [vx, 0]
            o.update(
                mode="BACKUP",
                cmd=[vx, 0.0, 0.0],
                width56_m=0.42 if getattr(s, "exit57", False) else corridor56(s, straight(s, -0.22)),
                remaining57=remaining,
                leg_seq=getattr(self.back, "seq", None),
            )
            return o
        # At a constriction follow a feasible local arc before the coarse
        # 22.5-degree lattice or unilateral flank steering can request a pivot.
        bearing = wrap(math.atan2(person[1], person[0])-s.yaw)
        active = self.passage.world is not None
        if (range_agrees and not self.stuck and risk == "CLEAR"
                and (active or (gap >= self.gap + .60 and abs(bearing) < .85))):
            guide = self.passage.guide(s,p,person,o)
            if guide is not None:
                error, live = guide
                if abs(error) > .23 and door_pivot(error,"PASSAGE_ALIGN"):
                    return o
                curves = [(k,None) for k in steering(error,self.prev)] if abs(error) <= .23 else []
                if self.passage.approach and curves:
                    sign = math.copysign(1., wrap(self.passage.world.heading-s.yaw))
                    curves.extend((sign*k,None) for k in (.2,.4,.6,.8,1.,1.2,1.4))
            else:
                curves = passage_curves(s, person, self.prev) if gap >= self.gap + .60 else []
            for curvature, margin in curves:
                cap = min(follow_speed(self.gap, gap, self.vmax), detour_cap(PASSAGE))
                vel = round(min(cap, float(self.prev[0])+.32*dt, DRIVE_W_RAD_S/max(.01,abs(curvature))), 5)
                w = max(-DRIVE_W_RAD_S, min(DRIVE_W_RAD_S, round(vel*curvature, 5)))
                if vel <= .001 or abs(w-self.prev[1]) > .9*dt + 1e-5:
                    continue
                cmd = [vel, 0., w]
                poses = rollout(s, vel, w, .56)
                width = corridor56(s, poses)
                # The long corridor probe can extend beyond the desired
                # following point. Check standoff on the stopping arc.
                if gap < self.gap+.60:
                    stop = rollout(s,vel,w)
                    if np.min(np.linalg.norm(stop[:,:2]-person,axis=1)) < self.gap-.005:
                        continue
                if (width < PASSAGE or sweep(s, poses) != "CLEAR"
                        or (guide is not None and not free(live,poses,.009))
                        or (guide is None and not target_visible(s, poses[-1,:2], person))
                        or np.linalg.norm(poses[-1,:2]-person) > gap-(.30 if guide is None else .05)
                        or sweep(s, rollout(s, vel, w, .15), True) != "CLEAR"):
                    continue
                mid = trajectory((np.asarray(twist)+cmd)*.5, DRIVE_LIMIT)[0]
                mid[:,:2] = mid[:,:2] @ rot(s.yaw).T
                mid[:,2] += s.yaw
                if sweep(s, mid, True, rear_ground=False) != "CLEAR":
                    continue
                self.prev[:] = [vel,w]
                self.door_entry = False
                self.route = self.alt = None
                o.update(mode="DRIVE", aim62="PASSAGE", result="PASSAGE_ARC", cmd=cmd,
                         range_cap63=cap, width56_m=width,
                         passage64=dict(curvature=round(curvature,3), margin_m=margin),
                         heading_error=round(float(poses[-1,2]-s.yaw),3),
                         route=ring(s,poses[:,:2]), yaw_path=np.round(poses[:,2]-s.yaw,3).tolist())
                return o
            if guide is not None:
                if abs(error) >= .025 and door_pivot(error,"PASSAGE_ALIGN"):
                    return o
                self.passage.reset()
                o["passage65"].update(state="PASSAGE_RECOVERY",reason="NO_CHECKED_ARC")
        elif self.stuck:
            self.passage.reset()
        if self.door_entry:
            # Recompute from measured displacement before the coarse lattice
            # can aim at a different corridor. No stored arc is executed.
            if range_agrees and risk == "CLEAR" and s.live60 and gap >= self.gap+.60:
                option = door_line(s,person)
                if option and door_pivot(option[0],"DOOR_ENTRY"):
                    return o
            self.door_entry = False
        global_goal = p[:2] + s.R @ goal
        cached = False
        if (
            self.route is not None
            and not self.stuck
            and np.linalg.norm(global_goal - self.goal) < 0.15
        ):
            path = self.route.copy()
            path[:, :2] = (path[:, :2] - p[:2]) @ s.R
            delta = np.arctan2(np.sin(path[:, 2] - s.yaw), np.cos(path[:, 2] - s.yaw))
            k = int(np.argmin(np.linalg.norm(path[:, :2], axis=1) + 0.17 * abs(delta)))
            path = path[k:]
            if len(path) > 1 and np.linalg.norm(path[0, :2]) < 0.13:
                path[0] = [0, 0, s.yaw]
                cached = sweep(s, dense(path)) == "CLEAR"
                if cached and self.bearing62 is not None:
                    # A stale straight route must not delay re-aiming at a moving
                    # person. Re-plan as soon as the current bearing drifts.
                    drift = abs(
                        wrap(math.atan2(person[1], person[0]) - self.bearing62)
                    )
                    if drift > 0.09:
                        cached = False
                        o["stale62"] = "BEARING"
                if cached and t - self.time >= 1.35:
                    # Do not switch sides merely because the cache timer fired.
                    # Hold only a rechecked detour with a still-obstructed direct
                    # corridor and a viable, visible endpoint at this new goal.
                    axis = person / max(np.linalg.norm(person), 1e-6)
                    along = s.hits @ axis
                    perp = np.array([-axis[1], axis[0]])
                    blocked = (
                        (along > 0)
                        & (along < gap - self.gap + 0.40)
                        & (abs(s.hits @ perp) <= 0.25)
                    ).any()
                    end = np.linalg.norm(path[-1, :2] - person)
                    cached = bool(
                        blocked
                        and self.gap <= end <= self.gap + 0.19
                        and target_visible(s, path[-1, :2], person)
                    )
                    if cached:
                        o["kept56"] = True
        # Invalidate a direct route once on entry into a new side approach.
        flank = getattr(s, "flank62", 0)
        if cached and flank and flank != self.bias62 and t - self.time >= 0.45:
            segment = s.cells(path[:14, :2])
            if inside(segment).all() and np.min(s.hint62[tuple(segment.T)]) < 0.45:
                cached = False
                o["early62"] = "RESCORE"
        if not cached:
            self.bias62 = flank
            self.bearing62 = math.atan2(person[1], person[0])
            mask = cspace(s)
            if self.stuck:
                # Do not repeatedly request a failed forward path. Prefer a verified retreat.
                path = []
                reason = "STALLED"
                expanded = 0
            else:
                path, reason, expanded = search(s, person, goal, self.gap, cost, mask)
            o.update(result=reason, expanded=expanded)
            self.route = None
            self.alt = None
            # An exhausted expansion budget does not establish a blocked exit.
            # A confirmed obstruction on the direct probe can still justify
            # pointing at a checked, improving exit. Never back on budget alone.
            if not len(path) and reason == "BUDGET":
                if (risk == "CLEAR" and range_agrees and gap >= self.gap+.60
                        and getattr(s, "live60", False) and hasattr(s,"live_grid62")
                        and sweep(s, straight(s,.56)) == "COLLISION"):
                    from recovery57 import escape, assess
                    option = escape(s, person)
                    if option:
                        _, delta, _ = option
                        angle = s.yaw+delta
                        end = .56*rot(angle)[:,0]
                        leg = dense(np.array([[0.,0.,angle],[*end,angle]]))
                        if (np.linalg.norm(person-end) < gap-.25 and assess(s,leg) == "CLEAR"
                                and door_pivot(delta,"BUDGET_EXIT")):
                            return o
                return wait("REPLAN_BUDGET")
            if not len(path):
                from recovery57 import escape

                if (reason in ("OVERLAP","NO_ROUTE") and risk == "CLEAR" and range_agrees
                        and getattr(s,"live60",False) and hasattr(s,"occupied63")
                        and gap >= self.gap+.60):
                    option = door_line(s,person)
                    if option and door_pivot(option[0],"DOOR_ENTRY"):
                        return o
                alt57 = escape(s, person)
                if alt57 and not self.stuck and reason == "NO_ROUTE":
                    _, ang, arc = alt57
                    if risk == "CLEAR":
                        o.update(
                            mode="PIVOT",
                            route=ring(s, arc[:, :2]),
                            width56_m=corridor56(s, arc),
                            cmd=[0.0, 0.0, math.copysign(0.30, ang)],
                            recovery57="TURN_TO_EXIT",
                        )
                        return o
                return retreat60(reason if reason else "NO_ROUTE")
            if sweep(s, dense(path)) != "CLEAR":
                # A rejected first primitive will repeat at a stationary pose.
                # A distant obstruction alone never authorizes a reverse.
                if (len(path) > 1 and risk == "CLEAR" and range_agrees
                        and getattr(s,"live60",False) and gap >= self.gap+.60
                        and sweep(s,dense(path[:2])) == "COLLISION"):
                    o.setdefault("passage65",{}).update(state="PASSAGE_RECOVERY",
                                                         reason="BLOCKED_ENTRY")
                    if hasattr(s,"occupied63"):
                        option = door_line(s,person)
                        if option and door_pivot(option[0],"DOOR_ENTRY"):
                            return o
                    return retreat60("BLOCKED_ENTRY")
                path = delayed_entry(s,path)
                if path is None:
                    return wait("REJECT_SWEEP")
                o["delayed_entry65"] = True
            self.time = t
            self.goal = global_goal
            raw = path
            path = smooth(s, early56(s, raw, person))
            self.route = path.copy()
            self.route[:, :2] = path[:, :2] @ s.R.T + p[:2]
            # Generate a second, independently checked route penalizing the first corridor.
            if (
                not sight(s, np.zeros(2), goal)
                or np.linalg.norm(raw[-1, :2]) + 0.24
                < np.linalg.norm(np.diff(raw[:, :2], axis=0), axis=1).sum()
            ):
                occupied = np.zeros_like(s.occ)
                scatter(occupied, s.cells(raw[:, :2]), True)
                alt, _, _ = search(
                    s,
                    person,
                    goal,
                    self.gap,
                    cost + 1.7 * np.maximum(0.0, 1.0 - distances(occupied) / 0.55),
                    mask,
                    budget=4000,
                )
                if len(alt) and sweep(s, dense(alt)) == "CLEAR":
                    self.alt = alt.copy()
                    self.alt[:, :2] = alt[:, :2] @ s.R.T + p[:2]
        else:
            o["result"] = "REUSED"
        if self.alt is not None:
            q = self.alt.copy()
            q[:, :2] = (q[:, :2] - p[:2]) @ s.R
            if np.linalg.norm(q[0, :2]) <= 0.08:
                q[0] = [0, 0, s.yaw]
                if sweep(s, dense(q)) == "CLEAR":
                    o["alternative"] = ring(s, q[:, :2])
        o["route"] = ring(s, path[:, :2])
        o["yaw_path"] = [round(wrap(q - s.yaw), 3) for q in path[:, 2]]
        # Unknown regions may appear in the proposed route, not in a verified near-field motion.
        cells = s.cells(path[:, :2])
        if not inside(cells).all():
            return wait("OUT_OF_MAP")
        o["unseen"] = int((~s.known[tuple(cells.T)]).sum())
        if risk != "CLEAR":
            return wait("MEASURED_" + risk)
        if len(path) < 2:
            # Refine the last few centimetres left by lattice discretization.
            finish = person * (1.0 - self.gap / gap)
            if np.linalg.norm(finish) > 0.21 or not target_visible(
                s, np.zeros(2), person
            ):
                return wait("GOAL_HOLD")
            path = np.array([[0.0, 0.0, s.yaw], [*finish, math.atan2(*person[::-1])]])
            if sweep(s, dense(path)) != "CLEAR":
                return wait("FINAL_SWEEP")
            o["route"] = ring(s, path[:, :2])
            o["yaw_path"] = [0.0, wrap(path[-1, 2] - s.yaw)]
        # Same gate on fresh, smoothed, reused and final approach routes.
        o["width56_m"] = corridor56(s, dense(path))
        if o["width56_m"] < PASSAGE:
            o["route"] = []
            return wait("NARROW_ROUTE", True)
        scale = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
        arc = np.cumsum(scale)
        h = min(len(path) - 1, int(np.searchsorted(arc, 0.34)) + 1)
        look = path[h, :2]
        head = (
            wrap(math.atan2(look[1], look[0]) - s.yaw)
            if np.linalg.norm(look) > 0.035
            else wrap(path[h, 2] - s.yaw)
        )
        # Steer straight at the person now. The lattice delays turns to stay on
        # known ground, which makes the robot finish stale straight segments
        # instead of re-aiming at a moving person. Keep the route for obstacle
        # avoidance: only override when the direct corridor is actually clear.
        direct = sight(s, np.zeros(2), goal) and direct_clear(s, goal)
        if direct:
            head = wrap(math.atan2(goal[1], goal[0]) - s.yaw)
            o["aim62"] = "PERSON"
        # Preserve an in-place pivot when the lattice turns before translating.
        j = min(len(path) - 1, int(np.searchsorted(arc, 0.065)) + 1)
        initial = wrap(path[j, 2] - s.yaw)
        if not direct and abs(initial) > 0.36:
            head = initial
        o["heading_error"] = round(head, 3)
        closing = max(0.0, gap - self.gap - 0.035)
        if not direct or flank or getattr(s, "approaching63", False) or abs(head) > .14:
            departing = 0.
        o["departing64"] = departing
        range_limit = follow_speed(self.gap, gap, self.vmax, departing)
        o["range_cap63"] = range_limit
        limit = range_limit
        if abs(head) > 0.14:
            limit = min(limit, 0.30)
        elif not direct:
            limit = min(limit, detour_cap(o["width56_m"]))
        feed = float(v @ (person / gap))
        requested = min(0.64 * closing + 0.50 * max(0, feed), max(0.07, arc[-1] * 0.85))

        def approach_speed(cap, angle):
            if abs(angle) > .39:
                return 0.0
            factor = 1.0 if abs(angle) <= .01 else 1.0 - abs(angle) / HEAD_CUT_RAD
            return min(cap, requested) * factor

        desired = approach_speed(limit, head)
        if getattr(s, "approaching63", False):
            # Ease into the bypass speed before reaching the hard turn limit.
            # A newly blocked path can still stop immediately.
            desired = min(desired, detour_cap(o["width56_m"]))
        if flank and desired > 0.04 and abs(head) < (0.30 if flank * head > 0 else 0.18):
            test_arc = rollout(s, max(0.10, desired), 0.0, 0.65)
            idx = s.cells(test_arc[:, :2])
            if inside(idx).all() and np.min(s.hint62[tuple(idx.T)]) < 0.41:
                # Prefer the freer tangent while the turn can still be made.
                off = -flank * 0.095
                avoid = rollout(s, max(0.10, desired), 1.45 * off, 0.65)
                ix = s.cells(avoid[:, :2])
                if (
                    inside(ix).all()
                    and sweep(s, avoid, True) == "CLEAR"
                    and np.mean(s.hint62[tuple(ix.T)])
                    > np.mean(s.hint62[tuple(idx.T)]) + 0.005
                    and np.min(s.hint62[tuple(ix.T)]) >= np.min(s.hint62[tuple(idx.T)])
                ):
                    head = (
                        off if head * flank >= 0 else -flank * max(abs(head), abs(off))
                    )
                    o["early62"] = "LEFT" if flank < 0 else "RIGHT"
                    o["aim62"] = "AVOID"
                    # Use the selected tangent, not the discarded person bearing.
                    o["heading_error"] = round(head, 3)
                    limit = min(range_limit, detour_cap(o["width56_m"]) if abs(head) <= .14 else .30)
                    desired = approach_speed(limit, head)
        wlim = DRIVE_W_RAD_S if desired > 0.005 else PIVOT_W_RAD_S
        yaw = float(np.clip(1.45 * head, -wlim, wlim))
        # On a moving approach, the guard scales v and w together. Propose
        # an achievable first yaw increment, then recheck that exact arc.
        step_yaw = 0.9 * dt
        if flank and desired > NEAR_V_MPS and self.prev[0] > NEAR_V_MPS:
            wide = o.get("aim62") == "AVOID" and o["width56_m"] >= .50 and self.vmax > .30
            accel = WIDE_DETOUR_YAW_ACCEL if wide else YAW_ACCEL
            step_yaw = min(step_yaw, accel * MOVE_INTERVAL_S)
        if (direct or o.get("aim62") == "AVOID") and self.prev[1] * yaw < 0:
            self.prev[1] = 0.0
        speed, turn = self.prev + np.clip(
            [desired, yaw] - self.prev, [-0.65 * dt, -step_yaw], [0.32 * dt, step_yaw]
        )
        speed = min(speed, limit)
        if speed > 1e-5:
            turn = float(np.clip(turn, -DRIVE_W_RAD_S, DRIVE_W_RAD_S))
        # Follow the lattice tangent, never a sustained curve cutting inside it.
        # Project the commanded curvature ahead against occupied cells only.
        # Ground and braking remain separate, shorter-horizon checks.
        if speed > 0.01 and abs(turn) > 0.001:
            reach = min(0.72, arc[-1], max(0.0, gap - self.gap))
            if reach > 0.23 and sweep(s, rollout(s, speed, turn, reach)) != "CLEAR":
                o["cut_rejected"] = round(float(turn), 4)
                # A new acceleration into a blocked arc must not repeatedly
                # reset the steering ramp. Only retest the prior tangent
                # during actual forward travel, never after a stop or pivot.
                previous = (self.prev[1] if applied_forward is not None and applied_forward > 0
                            and self.prev[0] > 0 else 0.)
                turn = gentler_turn(turn, previous, lambda w:
                                    sweep(s, rollout(s, speed, w, reach)) == "CLEAR")
                if turn:
                    o["gentler_turn64"] = round(float(turn), 4)
                elif sweep(s, rollout(s, speed, 0.0, reach)) != "CLEAR":
                    # Choose a pivot along the planned initial rotation or steer away from a side wall.
                    near = s.relative(s.hits)
                    flank = near[
                        (near[:, 0] > 0.0)
                        & (near[:, 0] < reach + 0.4)
                        & (abs(near[:, 1]) < 0.52)
                    ]
                    if len(flank) and abs(head) < 0.3:
                        steer = -math.copysign(0.22, float(np.median(flank[:, 1])))
                        if sweep(s, rollout(s, speed, steer, reach)) == "CLEAR":
                            turn = steer
        tests = []
        o["tests"] = tests
        for vel, w in dict.fromkeys(
            [
                (speed, turn),
                (min(speed, 0.30), turn),
                (speed * 0.5, turn),
                (speed, turn * 0.5),
                (speed, turn * 0.25),
                (speed, 0.0),
                (0.0, yaw),
            ]
        ):
            # Use exactly the same zero-translation twist for a pivot in
            # the sweep, telemetry and independent command verifier.
            if vel <= .001:
                vel = 0.
            if not vel and abs(w) < .001:
                continue
            if not w and abs(head) > 0.34:
                continue
            if vel > 0.001 and abs(head) > 0.55:
                continue
            if vel > 0.001:
                travel = min(max(0.035, gap - self.gap - 0.015), 0.56)
                if vel > 0.30:
                    travel = horizon46(vel, self.gap, gap)
                ground_travel = min(travel, 0.15)
            else:
                travel = ground_travel = 0.0
            poses = rollout(s, vel, w, travel)
            if vel == 0.0:
                a = np.linspace(0.0, math.copysign(min(abs(head), 0.33), w), 22) + s.yaw
                poses = np.column_stack([a * 0, a * 0, a])
            # Occupied cells are checked on the long horizon matching
            # follow56 front_clearance; unmapped floor is checked only on the
            # short horizon because forward motion maps new ground as it drives.
            status = sweep(s, poses)
            if status == "CLEAR":
                gposes = (
                    poses
                    if ground_travel == travel
                    else rollout(s, vel, w, ground_travel)
                )
                status = sweep(s, gposes, True)
            if status == "CLEAR":
                mid = trajectory((np.array(twist) + np.array([vel, 0, w])) * 0.5)[0]
                mid[:, :2] = mid[:, :2] @ rot(s.yaw).T
                mid[:, 2] += s.yaw
                status = sweep(s, mid, True, rear_ground=False)
            if (
                status == "CLEAR"
                and np.min(np.linalg.norm(poses[:, :2] - person, axis=1))
                < self.gap - 0.005
            ):
                status = "GAP"
            tests.append([round(vel, 4), round(w, 4), status])
            if status == "CLEAR":
                self.prev[:] = [vel, w]
                o.update(
                    cmd=[round(float(vel), 5), 0.0, round(float(w), 5)],
                    mode="DRIVE" if vel > 0.001 else "PIVOT",
                )
                return o
        self.route = None
        return wait("WAIT_" + (tests[0][-1] if tests else "ALIGN"))


class OcclusionStudy:
    """Counterfactual paths to the *last* fix. No changes to target, controller or command."""

    def __init__(self, config):
        self.config = config
        self.anchor = None
        self.planner = Local(*config)

    def update(self, r, p, s, state, bulk):
        people = (r.get("identity") or {}).get("candidates", [])

        def box(i):
            matches = [
                q.get("box")
                for q in people
                if q.get("id") == i and q.get("box") is not None
            ]
            if len(matches) != 1 or len(matches[0]) != 4:
                return None
            b = np.asarray(matches[0], float)
            if not np.isfinite(b).all() or (b[2:] <= b[:2]).any():
                return None
            return b

        if state is not None:
            rect = box(r["target_id"])
            self.anchor = (
                (r.get("task"), r["target_id"], rect, state[0].copy(), r["t_s"])
                if rect is not None
                else None
            )
            self.planner.cancel()
            return {}
        if self.anchor is None:
            return {}
        task, i, ref, xy, t = self.anchor
        b = box(i)
        if (
            task != r.get("task")
            or r.get("target_id") not in (None, i)
            or b is None
            or r.get("state")
            not in (
                "TRACK",
                "LOST",
                "UNCERTAIN",
                "CONFIRM",
                "REBOUND",
                "PARTIAL",
                "REVIEW",
            )
        ):
            self.anchor = None
            self.planner.cancel()
            return {}
        cx = (b[0] + b[2]) / 2
        mid = (ref[1] + ref[3]) / 2
        if not (
            ref[0] <= cx <= ref[2]
            and b[1] < mid
            and b[3] < ref[3]
            and b[3] - b[1] < ref[3] - ref[1]
        ):
            return {}
        person = s.local(xy, p)
        length = np.linalg.norm(person)
        if length <= self.planner.gap or not len(bulk):
            return {}
        axis = person / length
        pts = s.local(bulk, p)
        longitudinal = pts @ axis
        if not (
            (longitudinal > 0)
            & (longitudinal < length)
            & (abs(pts @ np.array([-axis[1], axis[0]])) <= 0.21)
        ).any():
            return {}
        if r["state"] in ("UNCERTAIN", "REVIEW"):
            return {"study": "AMBIGUOUS"}
        # A separate planner instance. Discard its hypothetical commands.
        q = self.planner.decide(
            s, p, r["t_s"], person, np.zeros(2), np.array([person]), r["path"]["twist"]
        )
        return {
            "study": "LAST_FIX_ONLY",
            "hint_route": q.get("route", []),
            "hint_id": i,
            "hint_age": round(r["t_s"] - t, 3),
            "hint_mode": q["mode"],
            "last_fix": ring(s, person),
        }


class Navigator:
    def __init__(self, gap=0.5, vmax=0.3):
        self.config = gap, vmax
        self.clear()

    def clear(self):
        self.scene56 = None
        from trail58 import Trail

        from pivot61 import Reorient
        from side63 import SideStep

        self.turn61 = Reorient()
        self.side63 = SideStep()
        self.trail58 = Trail()
        self.anchor60 = None
        self.wait_vision64 = None
        self.pause60 = None
        self.obs = Observations()
        self.study = OcclusionStudy(self.config)
        self.grid = Map()
        self.target = Target()
        self.local = Local(*self.config)

    def step(self, r, *, world=None, search=None):
        self.scene56 = None
        t0 = time.perf_counter()
        d = r.get("path", {})
        stale = r["follow6"]["why"] == "PROCESS_STALE"
        if not d.get("map47") or not d.get("strict32") or "map17" not in r:
            # Missing geometry can advance only the odometry clock. Keep the
            # tile timestamps unchanged; a discontinuity still forces reset.
            pose = d.get("pose_only63")
            if (d.get("status") == "SELF_REF_UNCERTAIN" and pose
                    and self.obs.prev is not None):
                _, _, _, reset, _ = self.obs.update(dict(r, path=pose), pose_only=True)
                if reset:
                    self.obs.prev = None
            self.side63.anchor = None
            self.anchor60 = self.pause60 = None
            self.local.cancel()
            self.obs.series.clear()
            self.study = OcclusionStudy(self.config)
            self.grid.ring_votes.fill(0)
            return dict(mode="STALE_OR_MISSING", cmd=[0.0, 0.0, 0.0])
        p, hits, raw, reset, n = self.obs.update(r, pose_only=stale)
        if stale or reset or len(self.obs.series) < 9:
            self.study = OcclusionStudy(self.config)
            self.grid.ring_votes.fill(0)
        binding = (r["task"], r.get("target_id"), d["map47"].get("epoch"))
        if reset or (self.anchor60 and binding[2] != self.anchor60[0][2]):
            self.anchor60 = self.pause60 = None
        if stale:
            self.side63.anchor = None
            if (
                self.local.back is not None
                and self.local.spent60 is not None
                and self.anchor60
                and self.anchor60[0] == binding
            ):
                self.pause60 = self.local.back
            self.local.cancel()
            self.target = Target()
            snapshot = self.grid.update(
                p,
                r["t_s"],
                hits,
                hits,
                raw,
                reset,
                fringe62=np.zeros(len(hits), bool),
                consecutive62=False,
            )
            return dict(
                mode="STALE_OR_MISSING",
                cmd=[0.0, 0.0, 0.0],
                memory=True,
                occupied=int(snapshot.occ[1:-1, 1:-1].sum()),
                edges=ring(snapshot, snapshot.boundary()),
            )
        if reset:
            self.local = Local(*self.config)
            self.target = Target()
        f = np.array(r["map17"].get("floor50", r["map17"]["floor"]), float).reshape(
            -1, 2
        )
        if not d.get("registered") or not d["map47"].get("epoch"):
            f = f[:0]
        else:
            f = f[np.isfinite(f).all(axis=1)]
        floor = f * D @ rot(p[2]).T + p[:2]
        warning = np.array(
            [
                q[:2]
                for key in ("drops", "weak")
                for q in r["map17"].get(key, [])
                if isinstance(q, (list, tuple)) and len(q) >= 2
            ],
            float,
        ).reshape(-1, 2)
        from boundary62 import classify, approach, weak_pending

        fringe = classify(r)
        fringe_mask = np.zeros(len(hits), bool)
        if fringe:
            cells62 = np.rint((hits - p[:2]) @ rot(p[2]) / D).astype(int)
            fringe_mask = np.array([tuple(x) in fringe for x in cells62], bool)
        review62 = None
        if not reset and self.grid.tip62.soft.any() and len(raw):
            pending = weak_pending(r)
            if pending:
                cells62 = np.rint((raw - p[:2]) @ rot(p[2]) / D).astype(int)
                mask62 = np.array([tuple(x) in pending for x in cells62], bool)
                review62 = raw[mask62]
                # Reject mixed votes after transformation to the map frame.
                if len(review62) and (~mask62).any():
                    from grid50 import rounded

                    bins = rounded((raw - self.grid.origin) @ self.grid.R)
                    denied = set(map(tuple, bins[~mask62]))
                    review62 = review62[[tuple(k) not in denied for k in bins[mask62]]]
        occupied = np.asarray(r["map17"].get("occ", []), float).reshape(-1, 2)
        distant = r["map17"].get("distant63", [])
        if len(distant):
            occupied = np.vstack((occupied, distant))
        s = self.grid.update(
            p,
            r["t_s"],
            hits,
            floor,
            raw,
            reset,
            fringe62=fringe_mask,
            review62=review62,
            source62=self.obs.source62,
            consecutive62=len(self.obs.series) >= 9,
            bulk=self.obs.bulk,
            other=self.obs.other,
            guard=warning * D @ rot(p[2]).T + p[:2],
            occupied=occupied * D @ rot(p[2]).T + p[:2],
            observed_body=world.floor if world is not None else None,
            ray_world=world if d.get("evidence19",{}).get("range64") else None,
        )
        from maps57 import integrate

        if world is not None:
            s.bind_scan(world)
        integrate(s, r)
        front = r.get("strips57", {}).get("front", {})
        if front.pop("deferred", False) and world is not None:
            from recovery57 import strip_ground
            strip_ground(world, front, 1, scene=s)
        approach(s, r, self.obs.series[-2][0] if len(self.obs.series) >= 2 else None)
        s.live60 = bool(
            r.get("back57")
            and r.get("state") == "TRACK"
            and r.get("identity_check") in ("SINGLE", "DISTINCT")
            and r.get("status") == "OK"
        )

        def check_rear(back=None):
            strip = r.get("strips57", {}).get("rear", {})
            if not r.get("trail58") and strip.pop("deferred", False) and world is not None:
                from recovery57 import strip_ground

                strip_ground(world, strip, -1, scene=s)
            ok = self.trail58.check(r, s, back)
            s.map_gap64 = not ok and r["rear58"].get("reason") == "MAP_GAP"
            return ok

        s.rear = False
        retry = r.get("reverse_replan63")
        if retry and (retry["task"] != binding[0] or r["seq"] <= retry["after"]):
            retry = None
        s.reverse_hold63 = bool(r.get("reverse_hold63"))
        if retry:
            if retry["epoch"] == binding[2] and r.get("trail58"):
                s.retry63 = retry
            else:
                s.reverse_hold63 = True
        # Discard the stopped segment before evaluating target, forward route
        # and escape choices. Duplicate guard reports must not cancel a retry.
        leg = self.local.back or self.pause60
        if leg and (s.reverse_hold63 or (retry and getattr(leg, "retry_of", None) != retry["leg"])):
            self.local.cancel()
            self.anchor60 = self.pause60 = None
            self.trail58.segment = self.trail58.approved = None
        self.scene56 = s
        old = self.target.key
        state = self.target.update(r, p)
        lost_escape = bool(state is None and getattr(search, "can_retreat", None)
                           and search.can_retreat(r))
        carry = (self.trail58.continuation(r, self.local.back, lost_escape)
                 if self.local.spent60 is not None else None)
        back = self.local.back
        locked = (back and self.anchor60 and self.anchor60[0] == binding
                  and self.trail58.approved and self.trail58.approved[0] == (*binding, back.seq)
                  and r["identity"].get("prior_id") == self.trail58.approved[1])
        track_review = (locked and r.get("state") == "TRACK" and r.get("status") == "OK"
                        and r.get("identity_check") == "TARGET_OVERLAP"
                        and binding[1] == self.trail58.approved[1] and not r.get("api_error")
                        and d.get("registered") and not reset and r.get("back57") and r.get("trail58"))
        search_leg = (locked and back.trigger == "LOST_FRONT_BLOCKED"
                      and getattr(search, "retreat_context64", None) and search.retreat_context64(r)
                      and r.get("state") == r.get("identity_check") == "LOST"
                      and r.get("status") == "NO_TARGET" and r.get("target_id") is None
                      and search.ref[0] == self.trail58.approved[1])
        if carry and "other64" in carry and not search_leg:
            carry = None
        # Retain the original endpoint briefly on missing visual evidence.
        # This grants no motion and prevents SCAN from taking over mid-leg.
        if track_review or (search_leg and not lost_escape and not carry and r.get("detector_count")):
            if self.wait_vision64 is None or self.wait_vision64[0] != back.seq:
                self.wait_vision64 = back.seq, r["t_s"]
        else:
            self.wait_vision64 = None
        if carry is not None:
            s.retreat_owner63 = carry["owner"]
            binding = (binding[0], carry["owner"], binding[2])
        if self.target.key != old and carry is None:
            self.local = Local(*self.config)
        # Ordinary tracking and empty-scene search keep their original proofs.
        # Only a handoff or a weak frame needs the continuation-only contract.
        bridging = carry is not None and (
            carry["owner"] != r.get("target_id")
            or (r.get("state") == "TRACK" and not r["follow6"].get("valid"))
            or r.get("state") in ("CONFIRM", "REBOUND")
            or (r.get("state") == "LOST" and r.get("detector_count") != 0))
        if lost_escape or bridging:
            s.live60 = True
        if self.anchor60 and self.anchor60[0][0] == binding[0]:
            self.local.spent60 = self.anchor60[1]
            if (
                self.pause60
                and self.anchor60[0] == binding
                and s.live60
                and r["t_s"] - self.pause60[3] <= 5.5
            ):
                self.local.back = self.pause60
        self.pause60 = None
        if lost_escape and not bridging:
            # A confirmed obstacle within the nose's turning envelope takes
            # priority even if it appeared halfway through a search turn.
            xy = s.relative(s.hits)
            live = np.asarray(s.live_grid62.get("occ", []), float).reshape(-1, 2) * D
            xy = np.vstack((xy, live))
            near = xy[(xy[:, 0] > 0) & (xy[:, 0] <= L + .10)
                      & (abs(xy[:, 1]) <= B + D)]
            lost_escape = bool(len(near) or self.local.back is not None)
            if lost_escape and r["state"] == "REVIEW":
                from recovery57 import assess, yaw_path
                if self.local.back is None:
                    lost_escape = (r["detector_count"] == 1
                                   and all(assess(s, yaw_path(s, angle)) == "COLLISION"
                                           for angle in (.105, -.105)))
                if lost_escape and (self.local.back is None or self.local.back.trigger == "LOST_FRONT_BLOCKED"):
                    s.retreat_owner63 = None
                    binding = (binding[0], None, binding[2])
        if bridging or lost_escape:
            # Finish the locked leg by odometry before planning another action.
            o = self.local.decide(s, p, r["t_s"], None, None, None, d["twist"],
                                  applied_forward=r.get("applied57"),
                                  check_rear=check_rear, seq=r["seq"])
            if bridging:
                o["continuation63"] = carry
                o["visual_during_backup63"] = r["follow6"]["why"]
            else:
                o["lost_retreat63"] = True
                if r["state"] == "REVIEW":
                    o["review_retreat_m63"] = r["visual53"]["measured_m"]
                    o["review_owner63"] = binding[1]
                o["front_m63"] = round(float(near[:, 0].min()), 3) if len(near) else None
        elif (self.wait_vision64 and self.local.back is back
              and 0 <= r["t_s"] - self.wait_vision64[1] <= .40
              and 0 <= r["t_s"] - back[3] <= 5.5):
            self.local.prev[:] = 0.
            o = dict(mode="BACKUP_WAIT_VISION", cmd=[0., 0., 0.], lost_retreat63=bool(search_leg),
                     leg_seq=back.seq, attempt60=dict(trigger=back.trigger, phase="WAIT_VISION"))
        elif state is None:
            self.local.cancel()
            o = dict(
                mode={"PARTIAL": "VISIBLE_NO_FIX", "REVIEW": "VISIBLE_REVIEW"}.get(
                    r.get("state"), "NO_FIX"
                ),
                cmd=[0.0, 0.0, 0.0],
            )
        else:
            xy, v, h = state
            # Immediately re-evaluate an opened corridor instead of waiting for
            # the cached detour to expire. Never replace search by a straight command.
            if self.local.route is not None and len(self.grid.cleared):
                goal = s.local(xy, p)
                reach = np.linalg.norm(goal)
                if reach > self.local.gap:
                    axis = goal / reach

                    def corridor(pts):
                        f = pts @ axis
                        return (
                            (f > 0)
                            & (f < reach - self.local.gap + 0.4)
                            & (abs(pts @ np.array([-axis[1], axis[0]])) <= 0.25)
                        )

                    if (
                        corridor((self.grid.cleared - M) * D + s.offset).any()
                        and not corridor(s.hits).any()
                    ):
                        self.local.route = None
                        self.local.alt = None

            def try_pivot(plan):
                if not self.side63.anchor:
                    self.turn61.consider(r, s, plan, p, binding, self.local.gap)
                if plan["mode"] == "START_OVERLAP":
                    self.side63.consider(r, s, plan, p, binding, self.local.gap)

            o = self.local.decide(
                s,
                p,
                r["t_s"],
                s.local(xy, p),
                v @ s.R,
                s.local(h, p),
                d["twist"],
                applied_forward=r.get("applied57"),
                try_pivot=try_pivot,
                departing=(r.get("motion46") or {}).get("departing64", 0.),
                range_agrees=(r.get("xy_disagreement_m") is not None
                              and 0 <= r["xy_disagreement_m"] <= .15),
                check_rear=check_rear if s.live60 else None,
                seq=r["seq"],
            )
            if self.local.back is None and "turn61" not in o and "side63" not in o:
                try_pivot(o)
        if o["mode"] not in ("SIDESTEP", "PREPARE_SIDE"):
            self.side63.anchor = None
        if o["mode"] != "BACKUP_WAIT_VISION" and r.get("state") == "TRACK" and r.get("identity_check") not in (
            "DISTINCT",
            "SINGLE",
        ):
            o["mode"] = "IDENTITY_REVIEW"
        o["edges"] = ring(s, s.boundary())
        o.update(self.study.update(r, p, s, state, self.obs.bulk))
        if self.local.back is not None and self.local.spent60 is not None:
            self.anchor60 = (binding, self.local.spent60)
            if getattr(self.local.back, "retry_of", None) is not None:
                o["retry_of63"] = self.local.back.retry_of
        else:
            self.anchor60 = None
        if o.get("recovery57"):
            r["recovery57"] = o["recovery57"]
        if (o.get("attempt60") or {}).get("trigger") == "BLOCKED_ENTRY":
            o.setdefault("passage65",{}).update(state="PASSAGE_RECOVERY",reason="BLOCKED_ENTRY")
        o["edge62"] = dict(
            tips=sorted(fringe),
            released=s.released62,
            approach=getattr(s, "flank62", 0),
            reclassified63=getattr(s, "reclassified63", False),
            reviewed=len(s.review62),
            hints=getattr(s, "hint_cells62", 0),
            exit=getattr(s, "linear62", None),
        )
        o["selected53"] = r.get("target_id")
        o["state53"] = r.get("state")
        o["retired_bulk"] = ring(s, (self.grid.inferred - M) * D + s.offset)
        o["tentative"] = ring(s, s.local(self.obs.tentative, p))
        o["memory"] = not len(hits) and len(o["edges"]) > 0
        o.update(
            stable_samples=n,
            occupied=int(s.occ[1:-1, 1:-1].sum()),
            ms=round(1000 * (time.perf_counter() - t0), 3),
        )
        return o
