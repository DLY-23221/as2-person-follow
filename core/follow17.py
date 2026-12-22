"""AS2 local following. A proposed PID output has no authority until checked on this scan."""

from collections import deque
from pathlib import Path
from dataclasses import dataclass
import json, time, math
import numpy as np
from scipy.spatial import cKDTree
from path6 import field, floor_plane, MID, CELL
from stability68 import PLANE
from motion612 import Timeline, decode
from clock20 import Clock
from ground21 import GroundMemory
from association20 import association
from returns14 import Bank, features
from limits6 import horizon46, cap46, FORWARD46, MAX_V, MOVING_W, check_state, quiet
from core16 import process, FixedSupport, static_scan
from sweep16 import Limits, plan
from geometry42 import lookup42
from evidence19 import Confirmation
from person6 import Planner
from motion46 import Pace, Escape, nearby, room
from support24 import support, measured_history
from sway31 import short_motion

# Longer than the 240 ms frame expiry plus one nominal motion RPC.
# Trial values. Not a measurement of AS2 braking performance.
LIMIT = Limits(latency=0.40)
ZERO = [0.0, 0.0, 0.0]
PROBE = 0.56
FRONT = LIMIT.half_length + LIMIT.clearance + PROBE
SIDE = LIMIT.sweep_half_width


class SelfReferenceFailure(ValueError):
    def __init__(self, diagnostics):
        super().__init__("SELF_REF_UNCERTAIN")
        self.reference45 = {
            k: v
            for k, v in diagnostics.items()
            if k.startswith("anchor_") or k in ("registered", "match_min45")
        }


class RecordedBank(Bank):
    def __init__(self):
        # No online learning. Nothing placed in front of a live robot becomes a new template.
        with np.load(Path(__file__).with_name("reference17.npz"), allow_pickle=False) as data:
            self.trees = [cKDTree(features(data[k] / 2000.0)) for k in ("bank_a", "bank_b")]
            self.xyz_trees = [cKDTree(t.data[:, :3] * 18.0) for t in self.trees]
            from depth43 import TL

            self.head_rays = []
            for tree in self.trees:
                raw = tree.data[:, :3] * 0.018 - TL
                r = np.linalg.norm(raw, axis=1)
                use = (r >= 0.085) & (r <= 0.135)
                self.head_rays.append(cKDTree(raw[use] / r[use, None]))
            self.k = data["bins"]
            self.cap = data["peak"]


class StateHistory:
    """Read the dedicated SDK child's already timestamped state stream. No DDS in the UI."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.rows = deque(maxlen=48)
        self.clock = Clock()

    def drain(self):
        if self.path.exists():
            with self.path.open("rb") as fp:
                fp.seek(self.offset)
                for line in fp:
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if self.rows and (
                        row["t"] <= self.rows[-1]["t"] or row["source_ns"] <= self.rows[-1]["source_ns"]
                    ):
                        raise ValueError("STATE_CLOCK")
                    self.rows.append(row)
                    self.offset += len(line)

    def sample(self, t, stamp=None):
        self.clock.add(t, stamp)
        deadline = min(t + 0.108, time.monotonic() + 0.051)
        while True:
            self.drain()
            if len(self.rows) >= 6 and self.rows[-1]["t"] >= t:
                line = Timeline(
                    [dict(q, gyro=q["gyro_vec"]) for q in self.rows], self.clock.rate(self.rows)
                )
                self.clock.note["tail_error_ms"] = round(float(line.lag[-1]) * 1000, 3)
                if line.t[-1] >= t:
                    f = self.rows[-1]
                    why = check_state(f, time.monotonic())
                    if why != "OK":
                        raise ValueError(why)
                    return line, f
            if time.monotonic() >= deadline:
                raise ValueError("WAIT_STATE_SYNC")
            time.sleep(0.002)


@dataclass
class Map:
    floor: np.ndarray
    occupied: np.ndarray
    twist: tuple
    diag: dict
    weak: np.ndarray
    down: np.ndarray
    local: np.ndarray | None = None
    supported: np.ndarray | None = None
    stop33: np.ndarray | None = None


class Perception:
    def __init__(self, folder):
        self.bank = RecordedBank()
        self.evidence = Confirmation()
        from strict32 import Strict32

        self.strict32 = Strict32()
        self.ground = GroundMemory(online=True)
        self.fixed = FixedSupport()
        from joints29 import Reader

        self.joints = Reader(folder)
        self.filter_legs = False
        self.states = StateHistory(folder / "sport_state.jsonl")
        self.anchor = None
        self.startup = []

    def prepare(self, buf, stamp, seq, tc=None):
        t0 = time.monotonic()
        channels = {} if (self.strict32.corner_review or getattr(self,"capture_walls63",False)) else None
        raw, dt, info = decode(buf, stamp, channels=channels)
        if dt is None:
            raise ValueError(info["status"])
        good = np.isfinite(raw[:,0]) & np.isfinite(raw[:,1]) & np.isfinite(raw[:,2])
        if not good.all():
            raw, dt = raw[good], dt[good]
        if channels is not None:
            if not good.all():
                channels = {k: v[good] for k,v in channels.items()}
                channels["original_index"] = np.flatnonzero(good)
            info["channels64"] = channels
        if len(raw) < 80:
            raise ValueError("EMPTY_SCAN")
        prep = static_scan(raw, self.bank)
        joint = self.joints.scan(raw, dt, tc) if tc is not None else (None, {"status": "NO_TIME"})
        return (seq, stamp, raw, dt, info, prep, round(1000 * (time.monotonic() - t0), 3), joint)

    def frame(
        self, buf, stamp, tc, segments, seq=None, row=None, target=None, ready=None, identity34=None
    ):
        if ready is None:
            ready = self.prepare(buf, stamp, seq, tc)
        src, ns, raw, dt, info, prepared, cost, (limb, jnote) = ready
        if (src, ns) != (seq, stamp):
            raise ValueError("MIXED_SCAN")
        line, f = self.states.sample(tc, stamp)
        if self.anchor is None:
            stationary = quiet(f) and all(
                quiet(q) and q["mode"] == 3 and q["error"] == 0 for q in list(self.states.rows)[-5:]
            )
            plane = floor_plane(*raw.T) if stationary else None
            if (
                plane is None
                or plane[1] < 60
                or np.linalg.norm(plane[0][:2] - PLANE[:2]) > 0.065
                or abs(plane[0][2] - PLANE[2]) > 0.07
            ):
                self.startup.clear()
                raise ValueError("WAIT_STILL_FLOOR")
            if self.startup and not 0 < tc - self.startup[-1][0] <= 0.20:
                self.startup.clear()
            self.startup.append((tc, f["rpy"], plane[0]))
            if len(self.startup) < 10:
                raise ValueError("WAIT_STILL_REF")
            self.anchor = tuple(np.median([q[i] for q in self.startup], axis=0) for i in (1, 2))
        channels = info.get("channels64")
        rays = {} if channels is not None else None
        ground, occ, down, weak, d, _ = process(
            raw,
            dt,
            segments,
            line,
            {"t": tc},
            self.anchor,
            self.bank,
            self.fixed,
            0.10,
            audit18="rgb",
            prepared=prepared,
            joint_mask=limb if self.filter_legs else None,
            collect32=True, rays=rays,
        )
        d["joint29"] = dict(jnote, applied=bool(self.filter_legs and limb is not None))
        if not d["registered"]:
            failure = SelfReferenceFailure(d)
            # This exact scan already passed state synchronization and deskew.
            # The caller may maintain pose continuity, never reuse this scan.
            failure.state = f
            failure.imu_error = d.get("imu_error", 1.)
            raise failure
        d.update(prepare_ms=cost, span_ms=info["span_ms"], state_t=f["t"], pose_model=line.position_mode)
        if seq is not None:
            d["scan_ns"] = int(stamp)
        map_start = time.perf_counter()
        # Use the measured vertical-axis rate as well as body translation.
        twist = tuple(map(float, [*f["velocity"][:2], f["gyro"]]))
        d["short31"] = short_motion(self.states.rows)
        d["odom30"] = [*f["position"][:2], f["heading"]]
        env = Map(ground, occ, twist, d, weak, down, d.pop("_rgb18", None))
        cluster_start = time.perf_counter()
        points32 = d.pop("_points32")
        if rays is not None:
            src = rays["source"]
            for name in ("laser_xyz", "timestamp", "ring", "intensity"):
                if name in channels:
                    rays[name] = channels[name][src]
            if "original_index" in channels:
                rays["source"] = channels["original_index"][src]
            env.scan64 = rays
        if getattr(self, "capture_walls63", False):
            env.wall_input63 = points32
            env.raw_cdr64 = np.frombuffer(buf, dtype=np.uint8)
        env = build33(
            env, points32, self.strict32, self.evidence, self.bank, seq, tc, int(stamp)
        )
        support_start = time.perf_counter()
        d["cluster_ms63"] = round((support_start - cluster_start) * 1000, 3)
        env.place_features = d.pop("_place47", np.empty((0, 2), int))
        env.supported = self.ground.sample(env, f, tc, seq if seq is not None else self.evidence.counter)
        completed = time.perf_counter()
        d["support_ms63"] = round((completed - support_start) * 1000, 3)
        d["map_build_ms47"] = round((completed - map_start) * 1000, 3)
        if identity34 is not None:
            row, target = identity34.result()
        association(d, row, target, segments)
        return env


def refine(world, stamp, confirmation, bank, seq=None):
    """Turn the R6.18 positive candidate grid into the actual planner input."""
    world.occupied = confirmation.apply(
        world.occupied,
        world.floor,
        world.down,
        world.diag,
        stamp,
        bank,
        world.twist,
        seq,
        weak=world.weak,
    )
    return world


def build33(env, points, strict, safety, bank, seq, t, ns):
    # Sole writer of the live and preview occupancy maps. Unconfirmed
    # positive AND negative points cannot vote on clearance or on a stop.
    safety.counter += 1
    strict.observe(env, points, safety.counter if seq is None else seq, t, ns)
    env.stop33 = np.zeros_like(env.occupied)  # Legacy reader compatibility only.
    env.diag["guard33"] = dict(status="STRICT_ONLY", immediate=[], cells=[], drops=[])
    return env


def collision_source33(world, hits, stage):
    touched = set(map(tuple, hits))
    groups = []
    matched = set()
    for g in world.diag["evidence19"]["clusters"]:
        if g["points"] < 100 or g["count"] < 10 or g["decision"] != "CONFIRMED":
            continue
        cells_hit = touched.intersection(map(tuple, g["cells"]))
        if cells_hit:
            matched.update(cells_hit)
            groups.append(dict(points=g["points"], streak=g["count"], sign=g["sign"]))
    if not touched or touched != matched:
        raise ValueError("UNCONFIRMED_CELL38")
    return dict(
        source="GROUP_100X10", stage=stage, groups=groups, guard_labels=[], guard_status="STRICT_ONLY"
    )


class Intent:
    # PID intent only. No motion may leave Follow.step without a trajectory check.
    valid = True

    def choose(self, bearing, last, travel):
        return ("DIRECT", 0.0, 0.98) if travel else ("ROTATE_CLEAR", 0.0, 0.0)


def zero(p, why):
    p.update(valid=False, cmd=ZERO.copy(), reach=0.0, route="HOLD", why=why)
    p.pop("corridor38", None)
    p.pop("checked", None)
    p.pop("sweep17", None)
    return p


class Follow:
    def __init__(self, cfg, goal, brake_test=None, max_forward=MAX_V):
        if max_forward not in FORWARD46 or (brake_test and max_forward != MAX_V):
            raise ValueError("invalid speed profile")
        self.max_forward = max_forward

        self.pace = Pace()
        self.escape = Escape()
        from route48 import Guide

        self.guide = Guide()
        self.enabled48 = True
        self.prev46 = None
        self.brake_test = brake_test
        self.last_curve = None
        from bearing44 import Filter

        self.filter44 = Filter()
        self.pid = Planner(cfg, goal, brake_test or MAX_V)

    def reset(self):
        self.last_curve = None
        self.prev46 = None
        self.pace.samples.clear()
        self.pid.reset()
        self.filter44.reset()

    def step(self, r, world, failure=None, search=None):
        p = self.pid.step(r, Intent(), None if self.brake_test else self.filter44)
        if not self.brake_test:
            self.filter44.update(r, p, self.pid.goal)
            self.pace.apply(r, p, world)
            if not p["valid"] or not p["cmd"][0]:
                self.prev46 = None
        if search is not None and not self.brake_test:
            cue = search.inspect(r, world)
            if cue and not failure and p["why"] == "LOST":
                from seek43 import propose

                propose(p, cue, r["identity"]["prior_id"])
        if self.brake_test:
            p["trial37"] = self.brake_test
        meta = r["sweep17"] = dict(status="NOT_REQUESTED", tests=[])
        if not p["valid"] or not p["cmd"][0]:
            self.last_curve = None
        if not p["valid"]:
            self.guide.clear()
            return p
        if world is None:
            self.reset()
            meta["status"] = failure or "NO_SCAN"
            return zero(p, meta["status"])
        if not world.diag.get("registered"):
            self.reset()
            return zero(p, "SELF_REF_UNCERTAIN")
        d = field(world.floor if world.supported is None else world.supported)

        # All motion branches use the same finite boundaries on this scan.
        boundaries = lookup42(world.diag.get("evidence19") or {})
        meta["wall_cells42"] = len(boundaries)

        def test(label, tw, travel=0.0):
            grid = world.occupied
            verdict = plan(
                grid, world.floor, tw, LIMIT, travel, d, world.diag.get("support21"), bounds42=boundaries
            )
            verdict["stage"] = label
            initial = verdict["status"]
            if initial == "UNKNOWN_GROUND" and support(
                world,
                LIMIT,
                p["cmd"],
                label,
                verdict["poses"],
                d,
                self.brake_test,
                verdict.get("missing31"),
            ):
                verdict["status"] = "CLEAR"
                meta.setdefault("support24", []).append(label)
            if verdict["status"] == "UNKNOWN_GROUND" and measured_history(
                world, LIMIT, p["cmd"], label, tw, d
            ):
                verdict["status"] = "CLEAR"
                meta.setdefault("rear_ground30", []).append(label)
            if verdict["status"] == "UNKNOWN_GROUND" and not self.brake_test:
                from rear34 import covered

                if covered(world, LIMIT, p["cmd"], label, verdict, d):
                    verdict["status"] = "CLEAR"
                    meta.setdefault("rear34", []).append(label)
            if verdict["status"] == "UNKNOWN_GROUND":
                from terrain37 import review

                if review(world, LIMIT, label, verdict, d, tw):
                    verdict["status"] = "CLEAR"
                    meta.setdefault("rear37", []).append(label)
                    if world.diag.get("map47"):
                        meta.setdefault("supported47", []).append(label)
            if verdict["status"] == "UNKNOWN_GROUND" and not self.brake_test:
                from ground39 import within_stance

                if within_stance(world, LIMIT, label, verdict, d, tw, p["cmd"]):
                    verdict["status"] = "CLEAR"
                    meta.setdefault("rear39", []).append(label)
            if verdict["status"] == "UNKNOWN_GROUND" and not self.brake_test:
                from rear45 import review as rear_support

                if rear_support(world, LIMIT, p["cmd"], label, verdict, d, tw):
                    verdict["status"] = "CLEAR"
                    meta.setdefault("rear45", []).append(label)
            meta["tests"].append(
                dict(
                    label=label,
                    initial=initial,
                    missing31=verdict.get("missing31"),
                    stance39=verdict.get("stance39"),
                    rear45=verdict.get("rear45"),
                    cmd=list(map(float, tw)),
                    status=verdict["status"],
                    hits=verdict["hits"][:16],
                    stop_m=verdict.get("stop_m"),
                    probe_m=travel,
                    wall_cells42=verdict.get("wall_cells42", 0),
                )
            )
            return verdict

        guide = None
        points48 = nearby(world)
        if self.enabled48 and not self.brake_test and p["cmd"][0] > 0 and "search43" not in p:
            guide = self.guide.observe(r, p, world, points48, LIMIT)
            if guide:
                meta["guide48"] = guide
        else:
            self.guide.clear()

        def reject(v):
            self.reset()
            meta.update(status=v["status"], hits=v["hits"][:16], poses=v["poses"])
            if v["hits"]:
                a, b = min(v["hits"], key=lambda c: c[0] ** 2 + c[1] ** 2)
                meta["hit_xy_m"] = [round(a * CELL, 3), round(b * CELL, 3)]
                meta["at_origin"] = v.get("first_step") == 0
                if self.enabled48 and not self.brake_test:
                    meta["recovery48"] = "FOOTPRINT" if meta["at_origin"] else "REPLAN"
                    if guide is not None:
                        if meta["at_origin"]:
                            self.guide.contact = self.guide.last
                        self.guide.remember(world, guide["side"])
                meta["hit_kind"] = "DROP" if world.down[MID + a, MID + b] else "OCC"
                meta["blocked_stage"] = v["stage"]
                if world.diag.get("strict32"):
                    meta["collision33"] = collision_source33(world, v["hits"], meta["blocked_stage"])
                    p["collision33"] = meta["collision33"]
            return zero(p, v["status"])

        def accept(v):
            meta.update(status="CLEAR", poses=v["poses"])
            # Same candidate twist, same support checks, map before rim removal.
            if world.stop33 is None and world.diag.get("rim_delta"):
                old = world.occupied.copy()
                a, b = (np.asarray(world.diag["rim_delta"], int) + MID).T
                old[a, b] = True
                for row in meta["tests"]:
                    if row["status"] not in ("CLEAR", "IDLE"):
                        continue
                    prev = plan(
                        old,
                        world.floor,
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

        if not any(p["cmd"]):
            # An at-distance hold is always a zero command. It is not a travel clearance.
            p.update(checked=ZERO.copy(), sweep17="HOLD")
            meta["status"] = "AT_DISTANCE"
            return p
        vx, vy, w = map(float, p["cmd"])
        if vx > 0 and abs(w) > MOVING_W:
            w = float(np.copysign(MOVING_W, w))
            p["cmd"][2] = w
        if self.brake_test and (w != 0 or vy != 0 or vx <= 0 or p["distance"] < 2.5):
            return zero(p, "BRAKE_ALIGN")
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

        if vx <= 0:
            turn = short(p["cmd"])
            if (
                turn["status"] == "UNKNOWN_GROUND"
                and not moving
                and abs(w) > 0.15
                and p["why"] in ("ALIGN_ONLY", "ALIGN_DEPTH")
                and "search43" not in p
                and "yaw44" not in p
                and world.diag.get("map47")
                and not self.brake_test
                and (turn.get("missing31") or {}).get("largest_missing_map_x_m", 1) <= 0
            ):
                # The existing stationary stance can support a short turn. Recheck the full sweep.
                gentle = short([0.0, 0.0, math.copysign(0.12, w)])
                if gentle["status"] == "CLEAR":
                    meta["small_turn47"] = True
                    return accept(gentle)
            return accept(turn) if turn["status"] == "CLEAR" else reject(turn)

        probe = horizon46(vx, p["goal"], p["distance"])
        options = meta["routes38"] = []
        feasible = []
        key46 = p["task"], p["track"]
        prev = self.prev46
        self.prev46 = None
        if (
            not self.brake_test
            and prev
            and key46 == prev[0]
            and r["seq"] == prev[1] + 1
            and 0.04 <= r["t_s"] - prev[2] <= 0.165
            and w
            and abs(prev[3]) < abs(w)
        ):
            # Rate-limit the requested yaw before checking it. The independent
            # driver still scales both components together along the checked arc.
            budget = 0.45 * min(0.10, r["t_s"] - prev[2]) + (abs(prev[3]) if w * prev[3] > 0 else 0.0)
            if abs(w) > budget:
                meta["yaw_request46"] = w
                w = p["cmd"][2] = float(np.copysign(round(budget, 6), w))
        original = list(p["cmd"])
        key = (p["task"], p["track"])
        last = self.last_curve
        nominal = w / vx
        old_curve = last[2] if last and last[0] == key and 0 < r["t_s"] - last[1] <= 0.24 else nominal

        def evaluate(cmd, kind):
            desired = short(cmd)
            v = desired
            if v["status"] == "CLEAR":
                v = test("front_clearance", cmd, probe)
            option = dict(
                kind=kind,
                cmd=cmd,
                status=v["status"],
                stage=v["stage"],
                width_m=v.get("width_m"),
                selected=False,
            )
            options.append(option)
            if v["status"] == "CLEAR" and v["width_m"] >= 2 * SIDE:
                curve = cmd[2] / cmd[0]
                # Prefer passing corridors, then milder steering changes and extra room.
                cost = abs(curve - nominal) + 0.35 * abs(curve - old_curve) - v["width_m"]
                feasible.append((cost, option, desired, v))
            return v

        first = evaluate(original, "TARGET")
        pts = points48 if not self.brake_test else []
        # Do not drive out of an existing footprint conflict. A different heading
        # still starts inside this same footprint. Check again on each new scan.
        if (
            self.enabled48
            and not self.brake_test
            and first.get("first_step") == 0
            and first["status"] == "TRAJECTORY_BLOCKED"
            and world.diag.get("map47")
        ):
            return reject(first)
        early = None

        # On a first usable scan after footprint contact, prefer turning in
        # place to immediately accelerating straight into the previous pinch point.
        def reorient48():
            from route48 import preview_turn

            if moving or guide["source"] != "OBSERVED":
                return
            attempt = preview_turn(self.escape, guide, r, p, world, d, LIMIT, boundaries, probe, meta)
            if not attempt:
                return
            cmd, proof = attempt
            turn = short(cmd, "command")
            if turn["status"] != "CLEAR":
                p["cmd"] = original
                return
            self.escape.used = proof["budget"]
            self.escape.side = guide["side"]
            self.guide.remember(world, guide["side"])
            p.update(why="ALIGN_BLOCKED", route="ROTATE_CLEAR", reach=0.0, pivot46=proof)
            meta["pivot46"] = proof
            meta["recovery48"] = "TURN_LEFT" if cmd[2] > 0 else "TURN_RIGHT"
            self.pid.v.clear()
            return accept(turn)

        if guide and guide["recent"] and first["status"] == "CLEAR":
            turn_plan = reorient48()
            if turn_plan:
                return turn_plan
        chosen48 = None
        if guide and first["status"] in ("CLEAR", "TRAJECTORY_BLOCKED", "UNKNOWN_GROUND"):
            # Slower translation creates a tighter radius without increasing yaw rate.
            u = guide["speed"]
            for side in (guide["side"], -guide["side"]):
                if side != guide["side"] and (feasible or guide["source"] == "PREFERENCE"):
                    break
                alt = [u, 0.0, side * u]
                extra = guide["look"]
                extension = plan(
                    world.occupied,
                    world.floor,
                    alt,
                    LIMIT,
                    extra,
                    d,
                    world.diag.get("support21"),
                    bounds42=boundaries,
                )
                guide.setdefault("trials", []).append([side, extension["status"]])
                if extension["status"] != "CLEAR":
                    continue
                before = len(feasible)
                evaluate(alt, "CURVE48")
                if len(feasible) > before:
                    chosen48 = dict(
                        side=side,
                        look_m=extra,
                        width_m=extension["width_m"],
                        source=guide["source"],
                        extension="CLEAR",
                    )
                    self.guide.remember(world, side)
                    meta["recovery48"] = "BYPASS_LEFT" if side > 0 else "BYPASS_RIGHT"
                    feasible = feasible[-1:]
                    break
            p["cmd"] = original
        if feasible and len(pts) and not chosen48:
            look = min(1.05, max(probe, p["distance"] - 0.56))
            base = room(pts, original, LIMIT, look)
            meta["look46"] = dict(look_m=round(look, 4), direct_m=base)
            if base < 0.68:
                bound = min(vx, 0.07 if p["goal"] < 1.5 and p["distance"] < 1.5 else MOVING_W)
                # Rank the lattice cheaply, then sweep only better alternatives.
                candidates = []
                for ratio in (-1.0, -0.5, 0.0, 0.5, 1.0):
                    yaw = bound * ratio
                    if abs(w - yaw) < 1e-6:
                        continue
                    # Do not reverse an optional bypass in a single frame.
                    # A blocked nominal path still tries both sides independently.
                    if (
                        prev
                        and prev[0] == key46
                        and prev[1] + 1 == r["seq"]
                        and prev[3] * yaw < 0
                        and prev[4] == "EARLY"
                    ):
                        continue
                    alt = [vx, 0.0, yaw]
                    gain = room(pts, alt, LIMIT, look) - base
                    benefit = gain - 0.08 * abs(yaw - w) - 0.04 * abs(yaw - old_curve * vx)
                    if gain >= 0.015 and benefit > 0:
                        candidates.append((benefit, gain, alt))
                for benefit, gain, alt in sorted(candidates, reverse=True):
                    n = len(feasible)
                    extension = plan(
                        world.occupied,
                        world.floor,
                        alt,
                        LIMIT,
                        look,
                        d,
                        world.diag.get("support21"),
                        bounds42=boundaries,
                    )
                    if extension["status"] not in ("CLEAR", "UNKNOWN_GROUND"):
                        continue
                    evaluate(alt, "EARLY")
                    if len(feasible) > n:
                        _, opt, desired, ahead = feasible[-1]
                        if opt["width_m"] < feasible[0][1]["width_m"]:
                            continue
                        early = dict(
                            base=base,
                            gain=round(gain, 4),
                            look_m=round(look, 4),
                            extension=extension["status"],
                        )
                        feasible = [(-10.0, opt, desired, ahead)]
                        break
                if early is None:
                    feasible = feasible[:1]
        if (
            not feasible
            and not self.brake_test
            and first["status"] in ("UNKNOWN_GROUND", "TRAJECTORY_BLOCKED")
        ):
            missing = first.get("missing31") or {}
            if (
                first["status"] == "UNKNOWN_GROUND"
                and missing.get("largest_missing_edge_x_m", 1) <= 0
                and missing.get("largest_missing_map_x_m", 1) <= 0
            ):
                # First try a gentler curve with the same forward speed and the
                # same angular velocity as the old half-speed fallback. Require
                # containment in the supported stance, then replan all sweeps.
                if w and first["stage"] == "command" and first.get("stance39"):
                    from ground39 import within_stance

                    gentle = [vx, 0.0, w * 0.5]
                    if within_stance(world, LIMIT, "command", dict(first), d, gentle, gentle):
                        evaluate(gentle, "GENTLE")
                if not feasible:
                    evaluate([vx * 0.5, 0.0, w * 0.5], "SLOW_TARGET")
            if not feasible:
                limit = 0.07 if p["goal"] < 1.5 and p["distance"] < 1.5 else MOVING_W
                steer = min(limit, vx)
                for yaw in (0.0, steer * 0.5, -steer * 0.5, steer, -steer):
                    if abs(yaw - w) > 1e-6:
                        evaluate([vx, 0.0, yaw], "BYPASS")
        if feasible:
            _, opt, desired, ahead = min(feasible, key=lambda a: a[0])
            pace = r.get("motion46")
            if (
                not self.brake_test
                and self.max_forward > MAX_V
                and pace
                and not w
                and opt["kind"] == "TARGET"
                and first["status"] == "CLEAR"
                and abs(p["error_px"]) <= 29
            ):
                cap = min(self.max_forward, cap46(p["goal"], p["distance"]))
                ff = max(0.0, pace["v_target"] - 2 * pace["mad"])
                # Reserve the additional speed for a target moving away.
                # With no such evidence, keep the baseline even for a large gap.
                fast = round(min(cap, ff + 0.28 * max(0.0, p["distance"] - p["goal"] - 0.055)), 6)
                if ff > 0 and fast > MAX_V:
                    cmd = [fast, 0.0, 0.0]
                    extra = horizon46(fast, p["goal"], p["distance"])
                    a = short(cmd)
                    b = test("front_clearance", cmd, extra) if a["status"] == "CLEAR" else a
                    alt = dict(
                        kind="CATCH",
                        cmd=cmd,
                        status=b["status"],
                        stage=b["stage"],
                        width_m=b.get("width_m"),
                        selected=False,
                    )
                    options.append(alt)
                    pace.update(fast_request=fast, fast_probe_m=extra, fast_result=b["status"])
                    if b["status"] == "CLEAR" and b["width_m"] >= 2 * SIDE:
                        opt, desired, ahead, probe = alt, a, b, extra
                        pace.update(cap=cap, requested=fast, limited=bool(ff > cap))
                    else:
                        pace["fallback"] = "CHECKED_TARGET"

            opt["selected"] = True
            selected = opt["cmd"]
            p.update(cmd=selected, reach=probe)
            if opt["kind"] in ("BYPASS", "EARLY", "CURVE48"):
                p.update(route="DETOUR", why="DETOUR")
            self.prev46 = (key, r["seq"], r["t_s"], selected[2], opt["kind"])
            self.last_curve = (key, r["t_s"], selected[2] / selected[0])
            p["corridor38"] = dict(
                width_m=opt["width_m"],
                cmd=selected.copy(),
                probe_m=probe,
                kind=opt["kind"],
                direct=first["status"],
            )
            if chosen48:
                p["corridor38"]["guide48"] = chosen48
            if early:
                p["corridor38"]["early46"] = early
            meta["corridor38"] = p["corridor38"]
            meta["arc38"] = ahead["poses"]
            return accept(desired)
        p["cmd"] = original
        self.last_curve = None
        if not self.brake_test:
            # A short checked rotation can open a route too tight to enter in one arc.
            # The future leg is a planning hint only. Send only the checked turn.
            if guide and first["status"] == "TRAJECTORY_BLOCKED" and first.get("first_step", 0) > 0:
                turn_plan = reorient48()
                if turn_plan:
                    return turn_plan
            pivot = self.escape.choose(r, p, world, first, pts, d, LIMIT, boundaries)
            if pivot:
                cmd, proof = pivot
                turn = short(cmd, "pivot46")
                if turn["status"] == "CLEAR":
                    p.update(why="ALIGN_BLOCKED", route="ROTATE_CLEAR", reach=0.0, pivot46=proof)
                    meta["pivot46"] = proof
                    meta["recovery48"] = "TURN_LEFT" if cmd[2] > 0 else "TURN_RIGHT"
                    self.pid.v.clear()
                    return accept(turn)
                p["cmd"] = original
        if w and first["stage"] == "front_clearance":
            turn = short([0.0, 0.0, w], "turn_only")
            if turn["status"] == "CLEAR":
                p.update(why="ALIGN_ONLY", route="ROTATE_CLEAR", reach=0.0)
                self.pid.v.clear()
                return accept(turn)
        return reject(first)


def cells(mask):
    ix = np.argwhere(mask) - MID
    return ix[(abs(ix) <= 24).all(axis=1)].tolist()
