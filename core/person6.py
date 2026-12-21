"""Qwen selects the target. Only the current tracked mask may provide its position."""

from __future__ import annotations
import math
from pathlib import Path
import yaml
import numpy as np
from depth43 import estimate, Continuity
from bearing44 import aim, compare, aim_error, MAX_ERROR
from follow.control import PID
from semantic67 import PreviewLock, AutoLock
from identity43 import measures, explain
from identity40 import sample as sample40
from identity41 import assess
from track46 import VisualMemory
from scene55 import annotate, vision_reason, box_ok
from limits6 import MAX_V, MAX_W, number, CLOSE_MIN, CLOSE_SPEED, NOSE_M

ROOT = Path(__file__).resolve().parents[1]


def settings():
    return yaml.safe_load((ROOT / "configs/as2w.yaml").read_text(encoding="utf8"))


class Target:
    min_target_conf = 0.50

    def __init__(self, cfg, command, client=None, *, preview=False):
        self.lock = (
            PreviewLock(cfg, command, client) if preview else AutoLock(cfg, command, client=client)
        )
        self.clear(command)

    def clear(self, command):
        self.lock.reset(command)
        self.memory46 = VisualMemory()
        self.pending41 = None
        self.last40 = None
        self.ranges = Continuity()
        self.previous37 = None

    def pick(self, person, seq, capture_t):
        if not isinstance(self.lock, PreviewLock):
            raise ValueError("手动编号仅用于跟随预演")
        self.lock.use_pick(person, seq, capture_t)
        self.memory46 = VisualMemory()
        self.pending41 = None
        self.last40 = None
        self.ranges = Continuity()
        self.previous37 = None

    def update(self, r, frame, vision, people, xyz, t):
        lock = self.lock
        if any(not np.isfinite(p.feat).all() or not np.isfinite(p.confidence) for p in people) or len(
            {p.tid for p in people}
        ) != len(people):
            people = []
        note = dict(
            previous_state=lock.status,
            prior_id=lock.tid,
            last_seen_age_s=None if lock.last_seen is None else round(t - lock.last_seen, 5),
            candidates=[measures(lock, p) for p in people],
        )
        ids = [int(p.tid) for p in people]
        r.update(
            detector_count=vision.n_detected,
            track_ids=ids,
            identity=note,
            target_id=None,
            selector="qwen",
            status="NO_TARGET",
        )
        if vision.overlap_review is not None:
            r["overlap_review"] = vision.overlap_review
        anchor, recent = lock.anchor, lock.recent
        # The lock gets only a one-use hint for a continuous current track.
        item = next((c for c in note["candidates"] if c["id"] == lock.tid), None)
        current = sample40(r.get("task"), r.get("seq"), t, lock.tid, item["box"]) if item else None
        link = note["trajectory40"] = assess(self.last40, current, r, lock.cfg, self.pending41)
        self.memory46.review(r, current, item, lock.cfg, link, {p.tid: p.feat for p in people})
        self.pending41 = (self.last40, current) if link.get("check_next41") else None
        self.last40 = None
        lock.link40 = link
        target = lock.step(frame, people, t)
        lock.link40 = None
        if isinstance(lock, PreviewLock):
            r["selection67"] = lock.report(t)
            if lock.manual:
                r["selector"] = "manual_preview"
        r.update(state=lock.status, qwen_requests=lock.calls, api_error=lock.error)
        note["reason"] = explain(lock.status, lock, note["candidates"])
        if lock.status == "REBOUND":
            self.last40 = None
            self.ranges = Continuity()
            self.previous37 = None
        if target is None:
            r["identity_check"] = "REID_AMBIGUOUS" if lock.status == "UNCERTAIN" else lock.status
            return None
        note["reason"] = "ACCEPTED"
        r.update(
            target_id=int(target.tid),
            box=[int(i) for i in target.box],
            conf=round(float(target.confidence), 4),
        )
        if lock.status != "TRACK":
            why = lock.status
        elif vision.n_detected == 1 and ids == [target.tid] and not vision.overlap_review:
            why = "SINGLE"
        else:
            annotate(vision, target, anchor, recent)
            why = vision_reason(r)
        r["identity_check"] = why
        # Defer gallery updates until identity, competing boxes and range
        # have all been checked. The original Qwen-selected anchor stays fixed.
        if recent is not None:
            lock.recent = recent
        link["recent_updated"] = False
        if lock.status == "TRACK" and target.tid == note["prior_id"] and target.mask is not None:
            self.memory46.remember(current, item, target.feat, False)
        if target.mask is None or xyz is None:
            r["status"] = "NO_MASK_OR_SCAN"
            return target
        # Bind auxiliary recovery to an actual observation on the immediately
        # preceding scan, never to another identity or a held velocity.
        r["aim44"] = aim(r["box"], target.mask)
        prev = self.previous37
        self.previous37 = None
        key = (r.get("task"), r["target_id"])
        eligible = (
            why in ("SINGLE", "DISTINCT")
            and lock.status == "TRACK"
            and note["prior_id"] == target.tid
            and r["conf"] >= self.min_target_conf
        )
        prior = None
        if eligible and prev and prev[0] == key and prev[1] + 1 == r["seq"] and 0 < t - prev[2] <= 0.24:
            prior = (prev[3], prev[4], t - prev[2])
        pair = None
        if why == "TARGET_OVERLAP":
            from depth43 import project_pair

            pair = project_pair(xyz)
        review_wide = bool(getattr(self, "review_wide", False) and eligible and why == "SINGLE")
        met, ids39, _ = estimate(xyz, target.mask, prior37=prior, projected39=pair,
                                 review_wide=review_wide)
        r.update(self.ranges.update(met, t))
        if pair is not None and observation(dict(r, identity_check="DISTINCT"), True,
                                            min_conf=self.min_target_conf) == "OK":
            from people39 import review

            review(r, getattr(vision, "scene_masks39", ()), pair, ids39)
            eligible = r["identity_check"] == "DISTINCT"
        if eligible:
            primary = met.get("CAD_Z90", {})
            if r["status"] == "OK" and observation(r, True, min_conf=self.min_target_conf) == "OK":
                self.previous37 = (key, r["seq"], t, r["x_m"], r["y_m"])
            elif review_wide and met.get("review63") == "SEED_ONLY" and prior is None:
                candidate = met["primary63"]
                self.previous37 = (key, r["seq"], t, candidate["x_m"], candidate["y_m"])
            elif (
                r["status"] == "TWO_LAYERS"
                and primary.get("status") == "OK"
                and primary.get("largest_fraction", 0) >= 0.90
                and primary["support"] >= 25
            ):
                # A lone primary can seed review of the next scan but cannot move the robot.
                self.previous37 = (key, r["seq"], t, primary["x_m"], primary["y_m"])
        clear = r["identity_check"] in ("SINGLE", "DISTINCT")
        # An untracked overlapping proposal can pause motion but must not
        # overwrite the appearance. Keep only the observed same-ID box link.
        raw_only = (
            r["identity_check"] == "TARGET_OVERLAP"
            and ids == [target.tid]
            and link.get("used")
            and not any(x["relation"] == "FOREGROUND" for x in r.get("people39", {}).get("others", []))
        )
        if clear or raw_only or lock.status in ("LOCKED", "REBOUND"):
            self.last40 = sample40(r.get("task"), r.get("seq"), t, int(target.tid), r["box"])
        if (
            clear
            and eligible
            and recent is not None
            and item is not None
            and observation(r, True, min_conf=self.min_target_conf) == "OK"
            and lock.score is not None
            and (lock.score > 0.66 or (link.get("used") and item["recent_cos"] > 0.66))
        ):
            f = 0.85 * recent + 0.15 * target.feat
            norm = np.linalg.norm(f)
            if np.isfinite(norm) and norm > 0:
                lock.recent = f / norm
                link["recent_updated"] = True
                if not link.get("linked46") and current and self.memory46.boxes:
                    self.memory46.remember(current, item, target.feat, True)
        return target


def observation(r, short=False, *, min_conf=0.50):
    if r.get("identity_check") not in ("SINGLE", "DISTINCT"):
        return r.get("identity_check") or "TARGET_LOST"
    tid = r.get("target_id")
    if (
        r.get("state") != "TRACK"
        or not isinstance(tid, int)
        or tid <= 0
        or r["identity"].get("prior_id") != tid
        or r["track_ids"].count(tid) != 1
        or r["identity"].get("reason") != "ACCEPTED"
    ):
        return "TARGET_UNCERTAIN"
    box = r.get("box")
    if not box_ok(box) or not number(r.get("conf")) or not min_conf <= r["conf"] <= 1:
        return "WEAK_TARGET"
    if box[3] - box[1] < 105 or box[0] < 3 or box[2] > 1917:
        return "TARGET_EDGE"
    if r.get("status") != "OK":
        return r.get("status", "NO_RANGE")
    d, b, x, y, g, p = [
        r.get(k) for k in ("range_m", "bearing_deg", "x_m", "y_m", "xy_disagreement_m", "support")
    ]
    if (
        not all(number(q) for q in (d, b, x, y, g, p))
        or p < 25
        or not 0 <= g <= 0.20
        or x <= 0
        or d > 6.0
        or abs(d - math.hypot(x, y)) > 0.004
        or abs(math.degrees(math.atan2(y, x)) - b) > 0.1
    ):
        return "RANGE_UNCERTAIN"
    if short and x < CLOSE_MIN:
        return "PERSON_CLOSE"
    if not short and d < 1.23:
        return "PERSON_CLOSE"
    angles = compare(r)
    r["bearing44"] = angles
    if angles is None or abs(angles["delta_deg"]) > MAX_ERROR:
        return "RANGE_MISMATCH"
    return "OK"


class Planner:
    """Image-coordinate angular PID and independent range PID with a local path choice."""

    min_target_conf = 0.50

    def __init__(self, cfg, distance, max_forward=MAX_V):
        self.max_forward = max_forward
        self.goal = distance
        self.w = PID(cfg["control"]["kp_ki_kd_w"], MAX_W)
        self.v = PID(cfg["control"]["kp_ki_kd_v"], self.max_forward)
        self.reset()

    def reset(self):
        self.w.clear()
        self.v.clear()
        self.previous = None
        self.last_angle = 0.0
        self.approach = False
        self.turning = False

    def step(self, r, floor, smoother=None):
        p = dict(
            task=r["task"],
            seq=r["seq"],
            stamp=r["stamp_ns"],
            track=r.get("target_id"),
            goal=self.goal,
            valid=False,
            cmd=[0.0, 0.0, 0.0],
            why="WAIT",
            route="NONE",
            reach=0.0,
            gap_ms=r["gap_ms"],
        )
        r["follow6"] = p

        def halt(why):
            self.reset()
            p.update(why=why)
            return p

        if not number(p["gap_ms"]) or not 0 <= p["gap_ms"] <= 50:
            return halt("UNPAIRED")
        short = CLOSE_MIN <= self.goal < 1.5
        why = observation(r, short, min_conf=self.min_target_conf)
        if why != "OK":
            return halt(why)
        distance = r["range_m"]
        if short:
            # A turn must not inflate available space. Use forward depth.
            distance = min(distance, r["x_m"])
            p.update(close24=True, gap_est_m=round(distance - NOSE_M, 4))
        pixel = aim_error(r)
        p.update(distance=distance, error_px=pixel)
        if floor is None or not floor.valid:
            return halt("NO_SCAN" if floor is None else floor.info["status"])
        key = (p["task"], p["track"])
        now = r["t_s"]
        if self.previous and (key != self.previous[0] or not 0 < now - self.previous[1] <= 0.24):
            self.reset()
        dt = now - self.previous[1] if self.previous else 0.0
        self.previous = (key, now)
        # Position x=960 is the actual centre of the 1920-pixel image.
        angle = math.atan2(pixel, 540.0)
        self.turning = abs(pixel) > (17 if self.turning else 29)
        if self.turning:
            steer = smoother.smooth(r, pixel) if smoother is not None else pixel
            w = self.w.tick(math.atan2(steer, 540.0), dt)
            w = math.copysign(min(MAX_W, max(0.045, abs(w))) if w * angle > 0 else 0.045, angle)
        else:
            self.w.clear()
            w = 0.0
        self.approach = distance > self.goal + (0.055 if self.approach else (0.10 if short else 0.16))
        if short:
            p["distance_request26"] = "FOLLOW" if self.approach else "HOLD"
            if not self.approach:
                # A lateral change of the image centre cannot rotate a dog already at its gap.
                self.turning = False
                self.w.clear()
                w = 0.0
        uncertain = r["xy_disagreement_m"] > 0.15
        seek = self.approach and not uncertain and abs(angle) < math.radians(32)
        route, heading, reach = floor.choose(angle, self.last_angle, seek)
        p.update(route=route, reach=round(reach, 3))
        if route in ("BODY_BLOCKED", "NO_FLOOR", "NO_SCAN"):
            return halt(route)
        if route in ("PATH_BLOCKED", "FLOOR_UNKNOWN"):
            self.v.clear()
            self.last_angle = 0.0
            # No translation without clear floor. Retain centering only with a clear local footprint.
            if not w:
                return halt(route)
            why = "ALIGN_BLOCKED"
            vx = vy = 0.0
        elif not seek:
            self.v.clear()
            self.last_angle = 0.0
            vx = vy = 0.0
            why = "ALIGN_ONLY" if w else "AT_DISTANCE"
            if self.approach and uncertain:
                if not w:
                    return halt("RANGE_UNCERTAIN")
                why = "ALIGN_DEPTH"
        else:
            self.last_angle = heading
            speed = max(0.025, self.v.tick(distance - self.goal, dt))
            # Never accelerate through restricted clearance or an approach to the stand-off.
            speed = min(
                speed,
                0.52 * max(distance - self.goal, 0),
                self.max_forward,
                self.max_forward * max(0.30, min(1.0, (reach - 0.36) / 0.62)),
            )
            speed *= max(0.35, math.cos(2 * angle))
            vx = speed * math.cos(heading)
            vy = speed * math.sin(heading)
            why = "DETOUR" if route == "DETOUR" else ("APPROACH_TURN" if w else "APPROACH")
        if short and distance < 1.5:
            vx = min(vx, CLOSE_SPEED)
            w = max(-0.07, min(0.07, w))
        p.update(valid=True, why=why, cmd=[round(z, 6) for z in (vx, vy, w)])
        return p
