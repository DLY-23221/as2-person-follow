"""Bind one approved visual intent to its own lattice, controller and braking sweeps."""

from dataclasses import replace
import numpy as np
from follow17 import (
    Follow as Original,
    Intent,
    LIMIT,
    field,
    lookup42,
    plan,
    zero,
    collision_source33,
    MID,
    CELL,
    ZERO,
)
from limits6 import MAX_V, MOVING_W, horizon46
from tune63 import FORWARD_PROFILES, follow_speed, detour_cap
from tune63 import NEAR_V_MPS, NEAR_W_RAD_S, DRIVE_W_RAD_S, PIVOT_W_RAD_S
from grid50 import PASSAGE, rot
from nav50 import Navigator
from lattice50 import sweep, corridor56
from sweep16 import trajectory
from tune63 import SIDE_PROBE, BYPASS_PROBE, TARGET_CONF
from proof57 import tail_extent58

IDENTITY_HOLD_S = 1.5
IDENTITY_SCAN_W = 0.15
FINE_LIMIT = replace(LIMIT, max_step=.002)


class Follow(Original):
    def __init__(self, cfg, goal, brake_test=None, max_forward=MAX_V):
        if brake_test is not None or max_forward not in FORWARD_PROFILES:
            raise ValueError("invalid R6.63 speed profile")
        super().__init__(cfg, goal)
        self.max_forward = max_forward
        if max_forward > MAX_V:
            from person6 import Planner

            self.pid = Planner(cfg, goal, max_forward)
        self.pid.min_target_conf = TARGET_CONF
        from edge60 import EdgeReview

        self.edges60 = EdgeReview()
        self.nav = Navigator(goal - 0.36, max_forward)
        self.identity_stuck_since = None

    def reset(self):
        super().reset()
        self.identity_stuck_since = None
        if hasattr(self, "nav"):
            self.nav.local.cancel()

    def stale60(self):
        # Do not queue commands. Keep only the odometric endpoints of one
        # interrupted retreat for a fresh complete re-evaluation.
        n = self.nav
        if n.local.back is not None and n.local.spent60 is not None and n.anchor60:
            n.pause60 = n.local.back
        self.reset()

    def expire63(self, packet, *, pure):
        """Discard all command state. Only an ordinary forward path may survive."""
        local = self.nav.local
        keep = (pure and packet.get("valid") and packet.get("why") == "NAV_DRIVE"
                and packet["cmd"][0] > 0 and not packet.get("action57")
                and local.back is None and not local.stuck and local.route is not None)
        route, bearing = local.route, local.bearing62
        self.stale60()
        if keep:
            # Local.cancel leaves the original time, world goal and flank intact.
            # Local.decide still trims, sweeps and rechecks bearing at the new pose.
            local.route, local.bearing62 = route, bearing
        zero(packet, "PROCESS_STALE")
        return bool(keep)

    def _identity_scan(self, r, p, scene, short):
        # Identity stayed ambiguous past the hold window. Scan slowly toward the
        # last observed bearing instead of freezing; keep the nav state alive so
        # normal tracking resumes the moment identity resolves.
        deg = (r.get("aim44") or {}).get("ray_deg")
        sign = -1 if isinstance(deg, (int, float)) and deg < 0 else 1
        for sgn in (sign, -sign):
            cmd = [0.0, 0.0, sgn * IDENTITY_SCAN_W]
            motion = short(cmd)
            if motion["status"] not in ("CLEAR", "UNKNOWN_GROUND"):
                continue
            poses = trajectory(cmd, LIMIT, 0.0)[0]
            poses[:, :2] = poses[:, :2] @ rot(scene.yaw).T
            poses[:, 2] += scene.yaw
            if sweep(scene, poses) != "CLEAR" or corridor56(scene, poses) < PASSAGE:
                continue
            p.update(
                valid=True,
                cmd=cmd,
                why="IDENTITY_SCAN",
                route="IDENTITY_SCAN",
                checked=cmd.copy(),
                sweep17="CLEAR",
                reach=0.0,
            )
            return p
        return zero(p, "IDENTITY_BLOCKED")

    def step(self, r, world, failure=None, search=None):
        self.edges60.apply(r)
        p = self.pid.step(r, Intent(), None if self.brake_test else self.filter44)
        if r.get("tracking_error66"):
            # Never translate, search, or resume a retreat from a partial MOT update.
            self.reset()
            r["sweep17"] = dict(status="TRACKER_RESET", tests=[])
            r["nav50"] = dict(seq=r["seq"],task=r["task"],t=r["t_s"],
                              mode="TRACKER_RESET",cmd=ZERO.copy(),route=[],alternative=[])
            return zero(p,"IDENTITY_REVIEW")
        if not self.brake_test:
            self.filter44.update(r, p, self.pid.goal)
            self.pace.apply(r, p, world)
            if not p["valid"] or not p["cmd"][0]:
                self.prev46 = None
        if (
            search is not None
            and not hasattr(search, "inspect57")
            and not self.brake_test
        ):
            cue = search.inspect(r, world)
            if cue and not failure and p["why"] == "LOST":
                from seek43 import propose

                propose(p, cue, r["identity"]["prior_id"])
        if self.brake_test:
            p["trial37"] = self.brake_test
        meta = r["sweep17"] = dict(status="NOT_REQUESTED", tests=[])
        if not p["valid"] or not p["cmd"][0]:
            self.last_curve = None
        # Compute in the existing planning worker, on this exact scan.
        # The controller never consumes yesterday's route or the UI overlay.
        nav = self.nav.step(r, world=world, search=search if not failure and world is not None else None)
        nav.update(seq=r["seq"], task=r["task"], t=r["t_s"])
        r["nav50"] = nav
        if failure == "SELF_REF_UNCERTAIN" or r.get("path", {}).get("status") == "SELF_REF_UNCERTAIN":
            # Surface the real stop even while the visual target is LOST.
            self.reset()
            meta["status"] = "SELF_REF_UNCERTAIN"
            return zero(p, meta["status"])
        if r.get("identity_check") in ("SINGLE", "DISTINCT"):
            self.identity_stuck_since = None
        elif self.identity_stuck_since is None:
            self.identity_stuck_since = r["t_s"]
        action = None
        scene = self.nav.scene56
        from recovery57 import yaw_path, straight, assess, linear_exit, braking_exit

        if nav.get("continuation63"):
            r["seek57"] = dict(phase=nav["mode"], state=r["state"])
        elif nav["mode"] == "BACKUP_WAIT_VISION" and r["state"] == "TRACK":
            r["seek57"] = dict(phase=nav["mode"], state=r["state"])
            return zero(p, "IDENTITY_REVIEW")
        elif search is not None and hasattr(search, "inspect57") and not failure:
            action = search.inspect57(r, world, scene)
        if action and action[0] == "CENTER" and (self.brake_test or nav["mode"] != "NO_FIX"):
            action = None
        if "yaw44" in p:
            yaw = p.pop("yaw44")
            if (
                scene is None
                or r["state"] != "TRACK"
                or r["identity_check"] not in ("SINGLE", "DISTINCT")
                or not 0 < yaw["age"] <= 0.24
                or abs(p["cmd"][2]) != 0.07
                or nav["mode"] == "START_OVERLAP"
            ):
                return zero(p, "TARGET_UNCERTAIN")
            action = (
                "ALIGN",
                p["cmd"].copy(),
                yaw_path(scene, np.sign(p["cmd"][2]) * 0.08),
            )
            p["align57"] = yaw
        elif nav["mode"] == "SIDESTEP" and p["valid"] and r.get("side63"):
            action = ("SIDESTEP", nav["cmd"], None)
        elif (
            nav["mode"] in ("BACKUP", "PREPARE_BACKUP")
            and nav["cmd"][0] < 0
            and (nav.get("continuation63")
                 or (p["valid"] and r.get("identity_check") in ("SINGLE", "DISTINCT"))
                 or (nav.get("lost_retreat63") and p["why"] == r["state"] in ("LOST", "REVIEW")
                     and r.get("seek57", {}).get("phase") == nav["mode"]))
            and scene.rear
            and r.get("back57")
        ):
            arc = getattr(scene, "initial_exit63", None)
            if arc is None:
                arc = straight(scene, -getattr(scene, "probe58", 0.22))
            action = ("BACKUP", nav["cmd"], arc)
        if action:
            kind, cmd57, arc57 = action
            if kind in ("SCAN", "VIEWPOINT", "BYPASS") or nav.get("lost_retreat63"):
                p["track"] = nav.get("review_owner63") if kind == "BACKUP" else None
            p.update(
                valid=True,
                cmd=cmd57,
                close24=p["goal"] < 1.5,
                reach=0.0,
                why=kind + "57",
                route="CHECKED57",
                action57=kind,
            )
            receding = kind == "BACKUP" and cmd57[0] < 0 and cmd57[1:] == [0.0, 0.0]
            precise_turn = (kind == "SCAN" and r.get("state") == "LOST"
                            and arc57 is not None and arc57 is getattr(scene, "scan_arc63", None)
                            and cmd57[:2] == [0., 0.])
            margin57 = precise_turn or kind == "SIDESTEP" or (kind == "BACKUP" and (
                (arc57 is not None and arc57 is getattr(scene, "initial_exit63", None))
                or linear_exit(scene, arc57, receding)))
            if not margin57 and (kind == "BACKUP" or assess(scene, arc57) != "CLEAR"):
                if kind == "BACKUP":
                    nav.setdefault("attempt60", {})["phase"] = "SWEEP_VETO"
                    nav["edge62"]["exit"] = getattr(scene, "linear62", None)
                return zero(p, "PATH_BLOCKED")
        identity_stuck = bool(
            not p["valid"]
            and r.get("state") == "TRACK"
            and r.get("identity_check") not in ("SINGLE", "DISTINCT")
            and p.get("why") == r.get("identity_check")
        )
        if not p["valid"] and not identity_stuck and nav["mode"] != "BACKUP_BRAKE":
            self.guide.clear()
            return p
        if world is None:
            self.reset()
            meta["status"] = failure or "NO_SCAN"
            return zero(p, meta["status"])
        if not world.diag.get("registered"):
            self.reset()
            return zero(p, "SELF_REF_UNCERTAIN")
        if (
            failure
            or not world.diag.get("strict32")
            or not world.diag.get("map47")
            or world.diag.get("scan_ns") != p["stamp"]
            or self.nav.scene56 is None
        ):
            return zero(p, "NO_SCAN")
        if nav["mode"] == "BACKUP_BRAKE" and not action:
            # A stopped leg has no forward trajectory to check.
            meta.update(status="BACKUP_BRAKE", blocked_stage="BACKUP_BRAKE")
            return zero(p, "PATH_BLOCKED")
        reversing = bool(action and kind == "BACKUP")
        tail_verified = reversing and getattr(scene, "verified_tail58", False)
        d = None if tail_verified else field(scene.floor63)
        hist58 = reversing and getattr(scene, "trail58", False)
        tail_cells = tail_extent58(scene.probe58) if hist58 else 13
        if hist58:
            meta["rear58"] = r["rear58"].copy()
            meta["supported47"] = ["tail_strip"]
        # All motion branches use the same finite boundaries on this scan.
        boundaries = lookup42(world.diag.get("evidence19") or {})
        meta["wall_cells42"] = len(boundaries)

        def test(label, tw, travel=0.0):
            grid = scene.occupied63
            verdict = plan(
                grid,
                scene.floor63,
                tw,
                FINE_LIMIT if not travel and (reversing or (action and precise_turn)) else LIMIT,
                travel,
                d,
                world.diag.get("support21"),
                bounds42=boundaries,
                rear_ground=reversing,
                verified_tail=tail_verified,
                verified_tail_cells=tail_cells,
                retreat=tail_verified and receding,
            )
            verdict["stage"] = label
            initial = verdict["status"]
            if (
                label == "front_clearance"
                and 0 < tw[0] <= MAX_V
                and verdict["status"] == "UNKNOWN_GROUND"
                and not verdict["hits"]
                and not self.brake_test
            ):
                # The command sweep above already validated this frame's own
                # footprint, braking path, drops and obstacles. The longer
                # 0.56 m look-ahead must not veto on ground the front lidar has
                # not mapped yet; the next frame's measured sweep is the backstop.
                verdict["status"] = "CLEAR"
                meta.setdefault("front_ground_relaxed", []).append(label)
            meta["tests"].append(
                dict(
                    label=label,
                    initial=initial,
                    missing31=verdict.get("missing31"),
                    cmd=list(map(float, tw)),
                    status=verdict["status"],
                    hits=verdict["hits"][:16],
                    stop_m=verdict.get("stop_m"),
                    probe_m=travel,
                    wall_cells42=verdict.get("wall_cells42", 0),
                )
            )
            return verdict

        def reject(v):
            if reversing or nav["mode"] == "BACKUP_BRAKE":
                self.stale60()
            else:
                self.reset()
            meta.update(status=v["status"], hits=v["hits"][:16], poses=v["poses"])
            if v["hits"]:
                a, b = min(v["hits"], key=lambda c: c[0] ** 2 + c[1] ** 2)
                meta["hit_xy_m"] = [round(a * CELL, 3), round(b * CELL, 3)]
                meta["at_origin"] = v.get("first_step") == 0
                if self.enabled48 and not self.brake_test:
                    meta["recovery48"] = "FOOTPRINT" if meta["at_origin"] else "REPLAN"
                meta["hit_kind"] = "DROP" if world.down[MID + a, MID + b] else "OCC"
                meta["blocked_stage"] = v["stage"]
                if world.diag.get("strict32"):
                    meta["collision33"] = collision_source33(
                        world, v["hits"], meta["blocked_stage"]
                    )
                    p["collision33"] = meta["collision33"]
            return zero(p, v["status"])

        def accept(v):
            meta.update(status="CLEAR", poses=v["poses"])
            # Same candidate twist, same support checks, map before rim removal.
            if world.stop33 is None and world.diag.get("rim_delta"):
                old = scene.occupied63.copy()
                a, b = (np.asarray(world.diag["rim_delta"], int) + MID).T
                old[a, b] = True
                for row in meta["tests"]:
                    if row["status"] not in ("CLEAR", "IDLE"):
                        continue
                    prev = plan(
                        old,
                        scene.floor63,
                        row["cmd"],
                        LIMIT,
                        row["probe_m"],
                        d,
                        world.diag.get("support21"),
                    )
                    if prev["status"] == "TRAJECTORY_BLOCKED":
                        meta["blocked_before_rim"] = row["label"]
                        break
            p.update(checked=p["cmd"].copy(), sweep17="CLEAR")
            return p

        if not any(p["cmd"]) and not identity_stuck:
            # An at-distance hold is always a zero command. It is not a travel clearance.
            p.update(checked=ZERO.copy(), sweep17="HOLD")
            meta["status"] = "AT_DISTANCE"
            return p
        current = np.asarray(world.twist, float)
        if not np.isfinite(current).all():
            return zero(p, "BAD_STATE")
        moving = np.hypot(*current[:2]) >= 0.03 or abs(current[2]) >= 0.05
        if moving:
            result = test("measured", current)
            if result["status"] not in ("CLEAR", "IDLE"):
                return reject(result)

        def short(cmd, label="command"):
            p["cmd"] = cmd
            if moving:
                transition = test("transition", (current + np.array(cmd)) * 0.5)
                if transition["status"] not in ("CLEAR", "IDLE"):
                    return transition
            return test(label, cmd)

        scene = self.nav.scene56
        scanning = "search43" in p
        offset = False
        detour = False
        if action:
            cmd = cmd57
        elif scanning:
            if r.get("state") != "LOST":
                return zero(p, "LOST")
            cmd = p["cmd"].copy()
        else:
            if (
                r["state"] != "TRACK"
                or r["status"] != "OK"
                or nav.get("selected53") != p["track"]
            ):
                return zero(p, "TARGET_UNCERTAIN")
            if r.get("identity_check") not in ("SINGLE", "DISTINCT"):
                if self.identity_stuck_since is None:
                    self.identity_stuck_since = r["t_s"]
                if r["t_s"] - self.identity_stuck_since < IDENTITY_HOLD_S:
                    # A short same-track overlap is allowed to request ZERO only.
                    link = (r.get("identity") or {}).get("trajectory40") or {}
                    depth = r.get("people39") or {}
                    if (r.get("identity_check") == "TARGET_OVERLAP"
                            and link.get("used") and link.get("continuation")
                            and link.get("track") == p["track"] and (link.get("iou") or 0) >= .65
                            and depth and depth.get("reason") in (None, "NO_UNIQUE_TARGET")
                            and not any(q["relation"] in ("FOREGROUND", "UNRESOLVED")
                                        for q in depth.get("others", []))):
                        p["overlap_hold63"] = True
                    return zero(p, "IDENTITY_REVIEW")
                return self._identity_scan(r, p, scene, short)
            if nav["mode"] not in ("DRIVE", "PIVOT"):
                if nav["mode"] == "AT_DISTANCE" and p["distance"] <= p["goal"] + 0.10:
                    p.update(
                        cmd=ZERO.copy(),
                        why="AT_DISTANCE",
                        reach=0.0,
                        route="ROTATE_CLEAR",
                        checked=ZERO.copy(),
                        sweep17="HOLD",
                    )
                    meta["status"] = "AT_DISTANCE"
                    return p
                why = "UNKNOWN_GROUND" if "GROUND" in nav["mode"] else "PATH_BLOCKED"
                return zero(p, why)
            if not nav.get("route") or not PASSAGE <= nav.get("width56_m", 0) <= 1.0:
                return zero(p, "PATH_BLOCKED")
            v, _, w = nav["cmd"]
            if (
                not np.isfinite([v, w]).all()
                or v < 0
                or (nav["mode"] == "DRIVE") != (v > 0)
            ):
                return zero(p, "PLAN_INVALID")
            # An off-axis target is expected in a detour. Retain the visual
            # observation checks. Never reinterpret a depth hold as a turn.
            offset = bool(v > 0 and p["cmd"][0] <= 0)
            if offset and (
                p["why"] not in ("ALIGN_ONLY", "APPROACH_TURN", "APPROACH")
                or r["xy_disagreement_m"] > 0.15
                or p.get("distance_request26") != "FOLLOW"
            ):
                return zero(p, "RANGE_UNCERTAIN")
            # Use both controllers' speed bounds. Scale both components together
            # to retain the checked curvature, including the near-speed profile.
            vmax = follow_speed(p["goal"], p["distance"], self.max_forward,
                                nav.get("departing64", 0.))
            if offset:
                vmax = min(vmax, NEAR_V_MPS, 0.52 * (p["distance"] - p["goal"]))
            elif p["distance"] >= 1.5:
                vmax = min(vmax, p["cmd"][0])
            nav["range_cap63"] = min(nav.get("range_cap63", vmax), vmax)
            detour = nav.get("aim62") != "PERSON"
            if detour:
                vmax = min(vmax, detour_cap(nav["width56_m"]))
            if r.get("review63") or abs(w) > 0.20:
                vmax = min(vmax, MAX_V)
            wmax = NEAR_W_RAD_S if p["distance"] < 1.5 else (DRIVE_W_RAD_S if v else PIVOT_W_RAD_S)
            scale = min(1.0, vmax / v if v else 1.0, wmax / abs(w) if w else 1.0)
            cmd = [round(v * scale, 6), 0.0, round(w * scale, 6)]
            if cmd[0] > MAX_V:
                horizon = horizon46(cmd[0], p["goal"], p["distance"])
                fast_grid = scene.occupied63 | scene.warning63
                probes = [(cmd, horizon), (cmd, 0.)]
                if moving:
                    probes.append(((current + np.asarray(cmd)) * .5, 0.))
                    if detour:
                        probes.append((current, 0.))
                for twist, length in probes:
                    check = plan(fast_grid, scene.floor63, twist, LIMIT, length, d, rear_ground=False)
                    reason = check["status"]
                    if detour and reason == "CLEAR":
                        poses = trajectory(twist, LIMIT, length)[0]
                        poses[:, :2] = poses[:, :2] @ rot(scene.yaw).T
                        poses[:, 2] += scene.yaw
                        width = corridor56(scene, poses)
                        if length:  # plan() measures centred width for travel probes only
                            width = min(width, check["width_m"])
                        if cmd[0] > detour_cap(width):
                            reason = "DETOUR_WIDTH"
                    if reason != "CLEAR":
                        meta["speed_limited63"] = reason
                        scale = MAX_V / v
                        cmd = [MAX_V, 0.0, round(w * scale, 6)]
                        break
            if not any(cmd):
                return zero(p, "PATH_BLOCKED")
            p.update(why="NAV_DRIVE" if v else "NAV_PIVOT", route="LATTICE56")
        reach = (
            (0.24 if cmd[0] > 0 else getattr(scene, "probe58", 0.22) if cmd[0] < 0 else 0.0)
            if action
            else (horizon46(cmd[0], p["goal"], p["distance"]) if cmd[0] else 0.0)
        )
        side_step = bool(action and kind == "SIDESTEP")
        if side_step:
            reach = SIDE_PROBE
        if action and kind == "BYPASS":
            reach = BYPASS_PROBE
        if (
            action
            and cmd[0]
            and not (reversing and nav["mode"] == "BACKUP")
            and np.sign(current[0]) != np.sign(cmd[0])
            and abs(current[0]) > 0.04
        ):
            return zero(p, "BRAKE_BEFORE_HANDOFF")
        motion = short(cmd)
        if motion["status"] != "CLEAR":
            return reject(motion)
        near_width = 1.0
        if reach:
            label = "side_clearance" if side_step else "rear_clearance" if reversing else "front_clearance"
            ahead = test(label, cmd, reach)
            if ahead["status"] != "CLEAR":
                return reject(ahead)
            near_width = ahead["width_m"]
            meta["arc38"] = ahead["poses"]
        widths = [near_width]
        # Include the persistent map in the final braking and forward probe,
        # including any curvature change caused by speed limiting and rounding.
        tws = [(cmd, reach)]
        if moving:
            tws.extend([(current, 0.0), ((current + np.asarray(cmd)) * 0.5, 0.0)])
        for tw, travel in tws:
            if (
                not action
                and nav.get("recovery57") == "REORIENT61"
                and nav["mode"] == "PIVOT"
                and not travel
                and cmd[0] == 0
            ):
                from pivot61 import braking

                if not braking(scene, tw, LIMIT):
                    return zero(p, "TRAJECTORY_BLOCKED")
                widths.append(PASSAGE)
                continue
            if side_step or (action and precise_turn):
                from recovery57 import measured_clear

                if not measured_clear(scene, tw, LIMIT, travel=travel, scan=precise_turn):
                    return zero(p, "TRAJECTORY_BLOCKED")
                widths.append(PASSAGE)
                continue
            if reversing and margin57:
                if not travel and (tw[0] > 0 or tw[1] or tw[2]):
                    if not braking_exit(scene, tw, LIMIT, receding=receding):
                        meta.update(status="TRAJECTORY_BLOCKED", blocked_stage="reverse_braking",
                                    measured_twist=list(map(float, tw)))
                        return zero(p, "TRAJECTORY_BLOCKED")
                widths.append(PASSAGE)
                continue
            poses = trajectory(tw, LIMIT, travel)[0]
            poses[:, :2] = poses[:, :2] @ rot(scene.yaw).T
            poses[:, 2] += scene.yaw
            if sweep(scene, poses) != "CLEAR":
                return zero(p, "TRAJECTORY_BLOCKED")
            widths.append(corridor56(scene, poses))
        if action:
            widths.append(0.42 if margin57 else corridor56(scene, arc57))
            if kind == "BACKUP":
                widths.append(nav["width56_m"])
        elif not scanning:
            widths.append(nav["width56_m"])
        width = min(widths)
        if not PASSAGE <= width <= 1.0:
            return zero(p, "PATH_BLOCKED")
        p.update(reach=reach)
        if action:
            p["proof57"] = dict(
                kind=kind,
                cmd=cmd.copy(),
                width=width,
                task=p["task"],
                seq=p["seq"],
                track=p["track"],
                stamp=p["stamp"],
                reach=reach,
                identity=r["identity_check"],
                state=r["state"],
                clear=True,
                heading=float(world.diag["odom30"][2]),
                position=list(map(float, world.diag["odom30"][:2])),
                strip=nav["side_strip63"] if side_step else r.get("strips57", {}).get(
                    "rear" if kind == "BACKUP" else "front"
                ),
                remaining=r["seek57"]["remaining_m"] if kind == "BYPASS" else nav.get("remaining57"),
                leg_seq=r["seek57"]["leg_seq"] if kind == "BYPASS" else nav.get("leg_seq"),
                trail58=r["rear58"].copy() if hist58 else None,
                detectors=r.get("detector_count"),
            )
            if kind == "CENTER":
                for name in ("cause", "initial_deg", "bearing_deg", "turned_rad"):
                    p["proof57"][name] = r["seek57"][name]
            if kind == "BACKUP" and nav.get("retry_of63") is not None:
                p["proof57"]["retry_of63"] = nav["retry_of63"]
            if kind == "BACKUP" and nav.get("lost_retreat63"):
                p["proof57"]["lost_retreat63"] = True
                p["proof57"]["lost_target63"] = r["identity"].get("prior_id")
                if "weak_boxes63" in r:
                    p["proof57"]["weak_boxes63"] = r["weak_boxes63"]
                if "review_retreat_m63" in nav:
                    p["proof57"]["review_retreat_m63"] = nav["review_retreat_m63"]
                    if r["detector_count"] > 1:
                        p["proof57"]["review_boxes63"] = r["overlap_review"]["raw"]
            if kind == "BACKUP" and nav.get("continuation63"):
                p["proof57"]["continuation63"] = nav["continuation63"]
            elif hist58 and kind == "BACKUP":
                self.nav.trail58.approve(r, nav["leg_seq"])
            meta["action57"] = kind
            meta["margin57"] = bool(margin57)
            return accept(motion)
        p["corridor38"] = dict(
            width_m=width,
            cmd=cmd.copy(),
            probe_m=reach,
            kind="NAV56",
            task=p["task"],
            track=p["track"],
            seq=p["seq"],
            stamp=p["stamp"],
            off_axis=offset,
            detour63=detour,
            agreement=r.get("xy_disagreement_m"),
            identity=r["identity_check"],
            mode="SEARCH" if scanning else nav["mode"],
            proposal=cmd.copy() if scanning else nav["cmd"],
            scale=1.0 if scanning else scale,
            route_width_m=width if scanning else nav["width56_m"],
        )
        meta["corridor38"] = p["corridor38"]
        return accept(motion)
