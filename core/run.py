"""AS2 R6.48. The default mode computes velocities without constructing a motion client."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, Future
import contextlib
from collections import Counter
import datetime as dt
import os
from pathlib import Path
import re
import select
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import local43

local43.configure(False)
import cv2
import numpy as np
import host43
import panel6
from bundle6 import bundle
from link43 import latest, xyz
from workers47 import Latest, Background
from place47 import Place, valid as valid_place
from continuity26 import Continuity, paused_packet
from brake30 import target_profile, from_dir
from limits6 import (
    FORWARD46,
    MAX_W,
    MOVING_W,
    CLOSE_SPEED,
    BRAKE_SPEEDS,
    NOSE_M,
    MAX_ABS_VZ,
    MAX_SPEED_XY,
    MAX_V,
)
from follow17 import Perception, Follow, cells, zero, LIMIT, FRONT, SIDE, PROBE
from camera62 import CLASSES
from person6 import Target, settings
from semantic67 import notice
from drive6 import verified
from evidence19 import CONFIRM_FRAMES, blocking_causes
from review18 import Snapshots, evidence

from ui6 import Window, draw, ui_test
from field23 import cue, review
from vision45 import Vision45
from wire43 import emit
from core16 import POSITIVE_MIN, RGB_BRAKE_MIN


def vision_for(cfg, device):
    if device == "cpu":
        cfg["perception"]["imgsz"] = 640
    print("正在预热 YOLO11s-seg、BoT-SORT 和 ReID。", flush=True)
    v = Vision45(cfg["perception"], device)
    local43.verify_policy()
    v.model.predict(
        np.zeros((1080, 1920, 3), np.uint8),
        verbose=False,
        device=v.device,
        imgsz=cfg["perception"]["imgsz"],
        retina_masks=True,
        classes=CLASSES,
    )
    v.encoder(np.zeros((256, 128, 3), np.uint8))
    return v


def valid_command(line):
    return (
        0 < len(line) <= 250
        and all(c.isprintable() for c in line)
        and not any(c in line for c in ("$(", "&&", "../", "://", "|", ";"))
        and not line.lower().startswith(
            ("sk-", "turn", "cd ", "bash ", "export ", "python", "sudo ", "mark ")
        )
    )


def draw_map(hud, row):
    g = row.get("map17")
    if not g:
        return
    # Top-down inset, x forward, y left. No old circle or projected phantom route.
    pane = hud[418:647, 12:241]
    pane[:] = (44, 35, 22)

    def xy(x, y):
        return int(round(114 - 132 * y)), int(round(156 - 132 * x))

    def squares(points, color, size=3):
        for x, y in points:
            a, b = xy(x * 0.05, y * 0.05)
            cv2.rectangle(pane, (a - size, b - size), (a + size, b + size), color, -1)

    squares(g["floor"], (80, 74, 42))
    squares(row.get("old_landmarks47", ()), (154, 140, 154), 2)
    info = row.get("path", {}).get("map47", {})
    squares(info.get("rear", ()), (63, 192, 80), 2)
    if info:
        cv2.putText(
            pane,
            "REAR " + str(info["rear_cells"]) + "  " + row.get("site47", ""),
            (4, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (104, 242, 137),
            1,
            cv2.LINE_AA,
        )
    sw = row["sweep17"]
    arc = sw.get("arc38", [])
    if arc:
        for side in (-SIDE, SIDE):
            edge = [
                xy(x + 0.40 * np.cos(a) - side * np.sin(a), y + 0.40 * np.sin(a) + side * np.cos(a))
                for x, y, a in arc
            ]
            cv2.polylines(pane, [np.asarray(edge, dtype="i")], False, (211, 178, 96), 2)
        proof = sw["corridor38"]
        cv2.putText(
            pane,
            f"{proof['kind']} >= {proof['width_m'] * 100:.1f}cm",
            (6, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (237, 212, 144),
            1,
            cv2.LINE_AA,
        )
    for x, y, t in sw.get("poses", []):
        pt = [
            xy(x + a * np.cos(t) - b * np.sin(t), y + a * np.sin(t) + b * np.cos(t))
            for a, b in [(0.4, SIDE), (0.4, -SIDE), (-0.4, -SIDE), (-0.4, SIDE)]
        ]
        cv2.polylines(pane, [np.array(pt, dtype="i")], True, (133, 188, 65), 1)
    cv2.rectangle(pane, xy(0.36, LIMIT.half_width), xy(-0.36, -LIMIT.half_width), (195, 190, 170), 1)
    cv2.arrowedLine(pane, xy(-0.12, 0), xy(0.25, 0), (244, 241, 235), 2)
    removed = row.get("path", {}).get("evidence19", {}).get("changed", [])
    squares([c[:2] for c in removed], (153, 145, 135), 2)
    squares(g["weak"], (239, 117, 197), 2)
    audit = row.get("path", {}).get("evidence19", {})
    squares([v[:2] for v in audit.get("pending", [])], (235, 196, 68), 3)
    from geometry42 import lookup42

    rects = lookup42(audit)
    squares([cell for cell in g["occ"] if tuple(cell) not in rects], (41, 183, 240))
    for x0, y0, x1, y1 in rects.values():
        cv2.rectangle(pane, xy(x0 / 1000, y0 / 1000), xy(x1 / 1000, y1 / 1000), (90, 213, 118), -1)
    for group in audit.get("clusters", []):
        if group.get("kind42") == "BRANCH" and group["decision"] == "CONFIRMED":
            squares(group["cells"], (222, 106, 206))
    squares(sw.get("hits", []), (55, 50, 246), 4)
    peak = max((q["count"] for q in audit.get("clusters", []) if not q["protect"]), default=0)
    state = "CHECK" if peak < CONFIRM_FRAMES else "CONFIRMED"
    if row.get("path", {}).get("strict32"):
        state = f"{audit['max_points']}pt"
    action=sw.get("recovery48")
    if action:
        state=action.replace('_',' ')
    color = (248, 218, 90)
    cv2.rectangle(pane, (0, 198), (228, 228), (44, 35, 22), -1)
    cv2.putText(
        pane,
        state if action else f"{state} {peak}/{CONFIRM_FRAMES}",
        (9, 221),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    return hud


def render47(frame, people, row, status, mode, overlay, seen):
    hud = draw(frame, people, row, status, mode, overlay=overlay)
    draw_map(hud, row)
    return hud, seen, status


class Tap:
    def __init__(self, a, cfg, vision, target, panel, trace, out):
        self.a = a
        self.vision = vision
        self.target = target
        self.panel = panel
        self.trace = trace
        self.brake_test = getattr(a, "brake_test", None)
        self.max_forward = getattr(a, "max_forward", MAX_V)
        self.planner = Follow(cfg, a.distance, self.brake_test, self.max_forward)
        from seek43 import Search

        self.search = Search(cfg) if getattr(a, "auto_search", False) else None
        self.continuity26 = Continuity()
        self.perception = Perception(out)
        self.perception.filter_legs = getattr(a, "leg_filter", False)
        self.task = 1
        self.done = False
        self.command = a.command
        self.last = 0
        self.pool = None
        self.bg = None
        self.reader = None
        self.age47 = []
        self.planning47 = []
        self.prefetch34 = None
        self.ages = []
        self.waits = []
        self.total = 0
        self.prev = None
        self.counts = {
            key: Counter() for key in ["plans", "guard", "perception", "identity", "selection"]
        }
        self.metrics = Counter()
        self.ui_log = out / "ui_events.jsonl"
        self.snapshots = Snapshots(a, out)
        self.reason = "WAIT_FRAME"
        self.last_hit = None
        self.note = ""
        self.note_until = 0.0
        self.last_action23 = None
        self.prev_blocked = False
        self.window = Window(a.mode, self.action, a.width) if a.show else None

    def action(self, op, seen=None):
        if self.done:
            return
        if op == "start" and getattr(self.a, "auto_follow", False):
            print("自动模式无需 F。S 取消后用 R 或新描述开始新任务。", flush=True)
            return
        if op in ("start", "low"):
            requested = bool(self.a.live and seen and self.panel.click(op, seen))
            reason = self.reason if self.a.live else "PREVIEW_ONLY"
            detail = "" if not self.last_hit else f" X{self.last_hit[0]:+.2f} Y{self.last_hit[1]:+.2f}m"
            key = "F" if op == "start" else "L"
            if requested:
                self.note = key + " sent for recheck"
                print(key, "已发出复核申请，等待独立进程确认。", flush=True)
            else:
                if reason in ("READY", "STABILIZING") and op == "start":
                    reason = "WAIT_STILL_OR_FRESH_FRAME"
                self.note = key + " rejected  |  " + reason + detail
                print(key, "未受理，原因", reason, detail, "本次按键不会延后执行。", flush=True)
            self.note_until = time.monotonic() + (0.36 if requested else 1.1)
            self.metrics[op + ("_sent" if requested else "_rejected")] += 1
            with self.ui_log.open("a") as log:
                emit(
                    log,
                    t=time.monotonic(),
                    op=op,
                    task=self.task,
                    seq=self.last,
                    displayed_seq=seen.get("seq") if seen else None,
                    sent=requested,
                    why=reason,
                    hit_xy_m=self.last_hit,
                )
            return
        self.panel.cancel()
        self.note_until = 0.0
        self.planner.reset()
        if self.search:
            self.search.ref = None
        self.task += 1
        if op == "quit":
            self.done = True
        elif op == "stop":
            self.target.clear("")
            print("已撤销跟随。按 R 重新选人，或输入新描述。", flush=True)
        else:
            if op != "r":
                self.command = op
            self.target.clear(self.command)
            if getattr(self.a, "auto_follow", False):
                self.panel.send("new_task", task=self.task)
                print("已开始新的自动跟随任务，选中且路径通过后可自行起步。S 撤销。", flush=True)
            else:
                print("已撤销上次授权，正在重新选人。", flush=True)

    def input(self):
        if self.window:
            self.window.poll()
        if self.done:
            return
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            raw = sys.stdin.readline()
            if not raw:
                self.action("quit")
                return
            line = raw.strip()
            word = line.lower()
            if word in ("stop", "s", "停车", "停止"):
                self.action("stop")
            elif word in ("quit", "q", "退出"):
                self.action("quit")
            elif word == "r":
                self.action("r")
            elif (
                word in ("start", "f", "low", "l", "go", "turn")
                or word.startswith("pick")
                or not valid_command(line)
            ):
                print("F 和 L 请在图像窗口按。终端可输入新描述、stop、r 或 quit。", flush=True)
            else:
                self.action(line)

    def close47(self):
        if self.reader:
            self.reader.close()
            self.metrics["pair_replaced47"] = self.reader.overwritten
        if self.bg:
            self.bg.close()
            self.metrics["archive_skipped47"] = self.bg.skipped

    def poll(self, fds, start, end):
        if self.done:
            return
        self.panel.receive()
        if self.bg and self.bg.draw and self.bg.draw.done():
            hud, seen, status = self.bg.draw.result()
            self.bg.draw = None
            if (
                seen
                and seen == self.panel.displayed
                and seen["task"] == self.task
                and time.monotonic() - seen["t"] <= 0.30
            ):
                self.window.show(hud, seen, status)
        self.input()
        if self.done:
            return
        queue47 = 0.0
        if self.bg:
            if self.reader is None:
                self.reader = Latest(fds, self.perception.prepare)
            item = self.reader.take()
            if item is None:
                return
            pair, frame, job, acquired, decoded = item
            seq, rx, tc, stamp, jpg, raw = pair
            picked = time.monotonic()
            queue47 = 1000 * (picked - decoded)
            hit = True
            self.age47.append(queue47)
        else:
            pair = latest(fds, self.last)
            if not pair:
                return
            seq, rx, tc, stamp, jpg, raw = pair
            picked = time.monotonic()
            job = self.pool.submit(self.perception.prepare, raw, stamp, seq, tc) if self.pool else None
            cached, self.prefetch34 = self.prefetch34, None
            hit = bool(cached and cached[0] == (seq, rx, tc, stamp) and cached[1] == jpg)
            if hit:
                frame = cached[2].result()
            else:
                if cached:
                    cached[2].cancel()
                frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.metrics["skipped_sequences"] += max(0, seq - self.last - 1)
        self.last = seq
        if hit:
            self.metrics["prefetched34"] += 1
        if frame is None or frame.shape != (1080, 1920, 3):
            raise RuntimeError("RGB_SIZE_CHANGED")
        r = dict(
            seq=seq,
            task=self.task,
            stamp_ns=stamp,
            t_s=round(tc - start, 6),
            gap_ms=round((rx - tc) * 1000, 4),
        )
        # One outstanding scan. Start the masked part while CPU ReID and
        # target ranging run. Wait for this exact target at association().
        identity = Future()
        work = None
        marks = {}

        def launch(segments):
            nonlocal work

            def build():
                ready = job.result()
                marks["start"] = time.monotonic()
                return self.perception.frame(
                    raw, stamp, tc, segments, seq=seq, ready=ready, identity34=identity
                )

            work = self.pool.submit(build)

        try:
            people = (
                self.vision(frame, on_segments=launch)
                if job is not None and isinstance(self.vision, Vision45)
                else self.vision(frame)
            )
            target = self.target.update(r, frame, self.vision, people, xyz(raw, stamp), tc)
            notice(r)
            if (r.get("selection67", {}).get("event") or {}).get("retry_after_s"):
                self.metrics["qwen_retries_scheduled39"] += 1
            self.continuity26.inspect(r)
            link = (r.get("identity") or {}).get("trajectory40") or {}
            self.metrics["box_shape41"] += int(bool(link.get("used") and link.get("shape41")))
            self.metrics["box_return41"] += int(bool(link.get("restored41")))
            self.metrics["linked40"] += int(bool(link.get("used")))
            self.metrics["weak_initial40"] += int(bool(link.get("used") and link.get("weak_initial")))
            self.metrics["appearance_updates40"] += int(bool(link.get("recent_updated")))
            identity.set_result((r, target))
        finally:
            if not identity.done():
                identity.cancel()
        self.metrics["overlap_rechecked26"] += int(bool(r.get("scene26")))
        before = time.monotonic()
        g = None
        ready = None
        issue = None
        ref45 = {}
        try:
            ready = job.result() if job is not None else None
            r["worker_join_ms"] = round((time.monotonic() - before) * 1000, 3)
            g = (
                work.result()
                if work is not None
                else self.perception.frame(
                    raw, stamp, tc, self.vision.segments, seq=seq, row=r, target=target, ready=ready
                )
            )
        except ValueError as exc:
            self.perception.evidence.reset()
            if str(exc) == "WAIT_STATE_SYNC":
                self.perception.ground.interrupt()
            else:
                self.perception.ground.break_history()
            if self.perception.strict32 is not None:
                self.perception.strict32.reset()
            issue = str(exc)
            ref45 = getattr(exc, "reference45", {})
            if not ref45 and ready is not None and ready[:2] == (seq, stamp):
                from core16 import reference_stats

                # Same prepared scan even if another stage failed first.
                ref45 = reference_stats(*ready[5][5:7])
            if issue == "SELF_REF_UNCERTAIN":
                self.metrics["self_ref_failed45"] += 1
                for reason in ref45.get("anchor_failed45", []):
                    self.metrics["self_ref45_" + reason] += 1
        r["geometry_ms"] = round((time.monotonic() - before) * 1000, 2)
        clock_note = dict(self.perception.states.clock.note)
        r["path"] = dict(status=issue or "OK", clock20=clock_note, **ref45)
        self.metrics["clock_rate_frames"] += int(clock_note.get("mode") == "SHARED_RATE")
        if g:
            joint = g.diag.get("joint29", {})
            self.metrics["joint29_" + joint.get("status", "UNKNOWN")] += 1
            self.metrics["leg_matches29"] += int(joint.get("matches", 0))
            self.metrics["leg_left_cell29"] += int(joint.get("left_cell", 0))
            self.metrics["leg_removed29"] += int(g.diag.get("leg", 0))
            r["path"].update(g.diag, twist=g.twist)

        def plan_one():
            started = time.perf_counter()
            p = self.planner.step(r, g, issue, search=self.search)
            return p, round((time.perf_counter() - started) * 1000, 3)

        # The planner exclusively owns mutable controller state. No speculative
        # control. Only read immutable arrays for diagnostics in parallel.
        pending = self.pool.submit(plan_one) if self.bg else None
        if g:
            snapshot = dict(
                floor=cells(g.floor), occ=cells(g.occupied), weak=cells(g.weak), drops=cells(g.down)
            )
        p, cost47 = pending.result() if pending else plan_one()
        if g:
            r["map17"] = snapshot
        self.planning47.append(cost47)
        if r["sweep17"].get("recovery48"):
            self.metrics["plan48_"+r["sweep17"]["recovery48"]]+=1
        if r["sweep17"].get("supported47"):
            self.metrics["map_support47"] += 1
        if r["sweep17"].get("small_turn47"):
            self.metrics["small_turn47"] += 1
        info = r["path"].get("map47") or {}
        if info.get("bridge"):
            self.metrics["map_bridge47"] += 1
        if info.get("settled"):
            self.metrics["map_settle47"] += 1
        paused_packet(r, p, issue)
        if p.get("corridor38"):
            self.metrics["route38_" + p["corridor38"]["kind"]] += 1
        self.metrics["pivot46_frames"] += int(bool(p.get("pivot46")))
        self.metrics["velocity46_frames"] += int(bool(r.get("motion46")))
        self.metrics["velocity46_above_cap"] += int(r.get("motion46", {}).get("limited", False))
        self.metrics["return46_frames"] += int(
            r.get("identity", {}).get("trajectory40", {}).get("restored46", False)
        )
        self.metrics["rear45_frames"] += int(bool(r["sweep17"].get("rear45")))
        self.metrics["rear39_frames"] += int(bool(r["sweep17"].get("rear39")))
        self.metrics["people39_pass"] += int(r.get("people39", {}).get("result") == "DISTINCT")
        self.metrics["rear34_frames"] += int(bool(r["sweep17"].get("rear34")))
        self.metrics["rear37_frames"] += int(bool(r["sweep17"].get("rear37")))
        self.metrics["depth37_accepted"] += int(
            r.get("review37") == "SHARED_BACKGROUND" and r.get("status") == "OK"
        )
        self.metrics["depth37_nearer"] += int(r.get("review37") == "NEARER_LAYER")
        self.metrics["depth37_unresolved"] += int(r.get("status") == "TWO_LAYERS")
        self.metrics["support24_frames"] += int(bool(r["sweep17"].get("support24")))
        self.input()
        if self.done or self.task != r["task"]:
            return
        age = time.monotonic() - tc
        r["rx_to_result_ms"] = round(age * 1000, 2)
        ended = time.monotonic() >= end
        r["timing21"] = dict(
            jpeg_prefetch34=hit,
            plan_ms47=cost47,
            queue_ms47=round(queue47, 3),
            reader_lag_ms47=round(1000 * (acquired - rx), 3) if self.bg else None,
            parallel_window34_ms=round(1000 * max(0, before - marks.get("start", before)), 3),
            pick_ms=round(1000 * (picked - tc), 3),
            after_pair_ms=round(1000 * (picked - rx), 3),
            vision_and_target_ms=round(1000 * (before - picked), 3),
            plan_before_age=p["why"],
            ended=ended,
        )
        self.ages.append(r["rx_to_result_ms"])
        self.waits.append(r["timing21"]["after_pair_ms"])
        if not 0 <= age <= 0.18 or ended:
            # A later frame can be considered for resume, never this late packet.
            p["resume_eligible"] = bool(
                not ended
                and 0.18 < age <= 0.24
                and verified(dict(p, t=tc), self.brake_test, self.search is not None, self.max_forward)
            )
            if self.perception.strict32 is not None:
                self.perception.strict32.reset()
            self.metrics["expired_age" if age > 0.18 else "end_or_clock"] += 1
            self.planner.reset()
            self.perception.evidence.reset()
            self.perception.ground.interrupt()
            zero(p, "PROCESS_STALE")
        elif p["why"] == "UNKNOWN_GROUND":
            p["resume_eligible"] = bool(
                r.get("state") == "TRACK"
                and r.get("identity_check") in ("DISTINCT", "SINGLE")
                and not issue
            )
        if p["valid"] and not verified(
            dict(p, t=tc), self.brake_test, self.search is not None, self.max_forward
        ):
            self.planner.reset()
            zero(p, "PLAN_INVALID")
        direction = r.get("review44", {})
        if direction:
            self.metrics["torso44"] += int(r.get("aim44", {}).get("source") == "TORSO")
            self.metrics["turn_only44"] += int(p["valid"] and "yaw44" in p)
        if self.search:
            self.search.remember(r, p)
            phase = r.get("seek43", {}).get("phase")
            if phase:
                self.metrics["seek43_" + phase] += 1
            if "search43" in p:
                self.metrics["seek43_clear" if p["valid"] else "seek43_blocked"] += 1
        r["study30"] = target_profile(p)
        self.metrics["rear_ground30_frames"] += int(bool(r["sweep17"].get("rear_ground30")))
        self.metrics["peripheral30_frames"] += int("WEAK_PERIPHERAL30" in r.get("scene26", []))
        sent = p if self.a.live else zero(dict(p), "PREVIEW_ONLY")
        tpush = time.monotonic()
        s = self.panel.push(sent, tc)
        r["timing21"]["ack34_ms"] = round(1000 * (time.monotonic() - tpush), 3)
        # At most one immutable JPEG. Never advance tracking or state history
        # on a speculative frame. Re-read the latest pair on the next cycle.
        overlay = evidence(r, g.local if g else None, self.vision.segments)
        if self.bg:
            self.bg.record(g)
            r["site47"] = self.bg.place.status
            r["old_landmarks47"] = self.bg.place.overlay(g)
        if self.pool is not None and not self.bg and not ended:
            nxt = latest(fds, seq)
            if nxt and nxt[0] > seq:
                self.prefetch34 = (
                    nxt[:4],
                    nxt[4],
                    self.pool.submit(
                        cv2.imdecode, np.frombuffer(nxt[4], dtype=np.uint8), cv2.IMREAD_COLOR
                    ),
                )
        self.reason = s["why"]
        self.last_hit = (
            r.get("sweep17", {}).get("hit_xy_m") if p["why"] == "TRAJECTORY_BLOCKED" else None
        )
        if time.monotonic() < self.note_until:
            s = dict(s, ui_note=self.note)
        r["as2_feedback"] = s
        if self.a.live:
            tag, help_text = cue(r, s)
            r["operator23"] = tag
            if tag != self.last_action23:
                print("AS2", tag, " | ", help_text, flush=True)
                self.last_action23 = tag
        # Keep input polling, all plans and logs at full rate. Only drop an
        # occasional display redraw when a scan is queued behind the UI.
        skip_draw = (
            self.window
            and not self.snapshots.enabled
            and not getattr(self, "skipped_ui34", False)
            and age >= 0.14
            and p["valid"]
            and s.get("active")
            and not s.get("notice")
            and self.prev is not None
            and self.prev[:2] == (p["why"], s["why"])
        )
        self.skipped_ui34 = bool(skip_draw)
        r["timing21"]["skip_ui34"] = bool(skip_draw)
        if skip_draw:
            self.metrics["ui_skipped34"] += 1
        ui_started = time.monotonic()
        if (
            self.bg
            and self.window
            and not self.snapshots.enabled
            and (s.get("active") or not self.a.live)
        ):
            if self.bg.draw is None and not skip_draw:
                self.bg.draw = self.bg.renderer.submit(
                    render47, frame, people, dict(r), s, self.a.mode, overlay, self.panel.displayed
                )
            else:
                self.metrics["hud_coalesced47"] += 1
        elif (self.window and not skip_draw) or self.snapshots.enabled:
            hud = draw(frame, people, r, s, self.a.mode, overlay=overlay)
            draw_map(hud, r)
            self.snapshots.add(r, hud, ready)
            if self.window:
                self.window.show(hud, self.panel.displayed, s)
        r["timing21"]["display_save34_ms"] = round((time.monotonic() - ui_started) * 1000, 3)
        if "rgb18" in r:
            self.metrics["blocked_" + r["rgb18"]["state"]] += 1
        self.total += 1
        for key, val in zip(
            self.counts, [p["why"], s["why"], issue or "OK", r["identity_check"], r["state"]]
        ):
            self.counts[key][val] += 1
        self.metrics["selected"] += int(r["target_id"] is not None)
        self.metrics["forward"] += int(p["cmd"][0] > 0)
        self.metrics["turn"] += int(p["cmd"][2] != 0)
        self.metrics["both"] += int(p["cmd"][0] > 0 and p["cmd"][2] != 0)
        self.metrics["low_crossing_removed"] += r["path"].get("low_crossing_removed", 0)
        self.metrics["rim_removed"] += r["path"].get("rim_removed", 0)
        self.metrics["same_query_unblocked"] += int(
            bool(p["valid"] and r["sweep17"].get("blocked_before_rim"))
        )
        self.metrics["start_allowed_frames"] += int(s.get("can_start", False))
        audit = r["path"].get("evidence19", {})
        assoc = r["path"].get("assoc20", {})
        if assoc.get("result") == "DEPTH_CONFLICT":
            self.metrics["depth_conflicts"] += 1
            print(
                f"#{seq}  目标 {assoc['target_m']:.2f} m  雷达点 {assoc['return_m']:.2f} m  距离不同  {assoc.get('decision', 'KEEP')}",
                flush=True,
            )
        self.metrics["reclassified_cells"] += len(audit.get("changed", []))
        for tag, n in audit.get("reasons", {}).items():
            self.metrics["cells_" + tag] += n
        streak = max((q["count"] for q in audit.get("clusters", []) if not q["protect"]), default=0)
        self.metrics["max_streak"] = max(self.metrics["max_streak"], streak)
        if r.get("path", {}).get("strict32"):
            self.metrics["strict32_usable"] += 1
            self.metrics["strict32_max_points"] = max(
                self.metrics["strict32_max_points"], audit["max_points"]
            )
            self.metrics["strict32_100pt_frames"] += int(bool(audit["clusters"]))
        geo = audit.get("geometry42", {})
        self.metrics["wall_fit_frames42"] += int(bool(geo.get("planes")))
        self.metrics["wall_used_frames42"] += int(bool(r["sweep17"].get("wall_cells42")))
        self.metrics["small_branch_frames42"] += int(bool(geo.get("small_branches")))
        self.metrics["confirmed_branch_frames42"] += int(
            any(
                q.get("kind42") == "BRANCH" and q["decision"] == "CONFIRMED"
                for q in audit.get("clusters", [])
            )
        )
        self.metrics["pending_frames"] += int(bool(audit.get("pending")))
        self.metrics["confirmed_frames"] += int(bool(audit.get("confirmed")))
        self.metrics["protect_frames"] += int(bool(audit.get("immediate")))
        blocked = p["why"] == "TRAJECTORY_BLOCKED"
        self.metrics["blocked_runs"] += int(blocked and not self.prev_blocked)
        self.prev_blocked = blocked
        source = "--"
        if blocked:
            sw = r.get("sweep17", {})
            source = sw.get("collision33", {}).get("source") or blocking_causes(
                audit, sw.get("hits", []), r.get("map17", {}).get("drops", [])
            )
            if "BRAKE_ENVELOPE" in source or "DROP" in source:
                self.metrics["protect_frames"] += 1
            if sw.get("collision33", {}).get("guard_labels"):
                source += "/" + "+".join(sw["collision33"]["guard_labels"])
            self.metrics["blocked_by_" + source] += 1
            sw["source19"] = source
        msg = (p["why"], s["why"], issue, r["target_id"], r["state"], source)
        # This snapshot is for storage only. Map, plan, support, feedback and
        # statistics above all use the complete input, even for crowded scans.
        if len(r["path"].get("near18", ())) > 2048:
            r = dict(r, path=dict(r["path"], near18=r["path"]["near18"][:2048], near18_truncated=True))
        self.metrics["low_reference_review29_frames"] += int(
            any(x.get("risk22", {}).get("low_reference_review29") for x in audit.get("clusters", []))
        )
        r.pop("old_landmarks47", None)
        if self.bg:
            self.bg.log(self.trace, r)
        else:
            emit(self.trace, **r)
        if msg != self.prev or self.total % 12 == 0:
            print(
                f"#{seq}  {r['state']} ID={r['target_id']}  d={r.get('range_m', '--')}m  PLAN={p['why']} {p['cmd']}  AS2={s['why']}  F={'ok' if s.get('can_start') else '-'}  hit_xy={self.last_hit}  group={streak}/{CONFIRM_FRAMES}  cause={source}  MAP={issue or 'OK'}  {r['rx_to_result_ms']}ms",
                flush=True,
            )
            if p.get("pivot46"):
                print("PIVOT46  原地调整方向，逐帧重检", p["cmd"][2], "rad/s", flush=True)
            if r.get("motion46"):
                pace = r["motion46"]
                print(
                    "目标前向估速",
                    pace["v_target"],
                    "m/s  本帧直行上限",
                    pace["cap"],
                    "m/s  建议直行",
                    pace["requested"],
                    "m/s",
                    flush=True,
                )
            if r.get("path", {}).get("strict32"):
                print(
                    f"当前地图  单组最多 {audit['max_points']} 点  连续达标最长 {streak}/10  已确认组 {sum(c['count'] >= 10 for c in audit['clusters'])}",
                    flush=True,
                )
            if geo.get("planes"):
                print(
                    "墙面拟合",
                    len(geo["planes"]),
                    "独立点群",
                    geo["branch_groups"],
                    "未满百点的最大分支",
                    geo["max_small"],
                    "已确认墙面格",
                    r["sweep17"].get("wall_cells42", 0),
                    flush=True,
                )
            if r.get("people39"):
                detail = r["people39"]
                print(
                    "行人重叠复核",
                    detail["result"],
                    detail.get("reason", ""),
                    [(q.get("track"), q["relation"], q.get("x_m")) for q in detail["others"]],
                    flush=True,
                )
            if p.get("corridor38"):
                proof = p["corridor38"]
                print(
                    f"路线 {proof['kind']}  确认图可通过宽度下界 {proof['width_m'] * 100:.1f} cm  预查弧长 {proof['probe_m']:.2f} m",
                    flush=True,
                )
            if p["why"] == "UNKNOWN_GROUND":
                for test in r.get("sweep17", {}).get("tests", []):
                    gap = test.get("missing31")
                    if gap and test["status"] == "UNKNOWN_GROUND":
                        print(
                            f"地面观测不足 {test['label']}  最远缺口格 (前,左) {gap['cell_xy_m']} m  到已观测地面 {gap['farthest_m']} m  允许 {gap['support_m']} m",
                            flush=True,
                        )
            if s.get("why") == "BRAKE_INTERRUPTED":
                print("单次标定中断", s.get("trial_outcome"), "确认停稳后按 Q 保存", flush=True)
            if r.get("api_error") and r["state"] != "RETRY_WAIT":
                print("选人接口", r["api_error"], "可按 R 重选。", flush=True)
        self.prev = msg

    def summary(self):
        return dict(
            processed=self.total,
            plan_p50_p95_ms47=np.percentile(self.planning47, [50, 95]).round(3).tolist()
            if self.planning47
            else [],
            queue_p50_p95_ms47=np.percentile(self.age47, [50, 95]).round(3).tolist()
            if self.age47
            else [],
            site47=dict(name=self.bg.place.name, sessions=self.bg.place.sessions, error=self.bg.error)
            if self.bg
            else None,
            age_p50_p95_max_ms=np.percentile(self.ages, [50, 95, 100]).round(2).tolist()
            if self.ages
            else [],
            wait_p50_p95_max_ms=np.percentile(self.waits, [50, 95, 100]).round(2).tolist()
            if self.waits
            else [],
            **self.counts,
            **self.metrics,
            qwen_requests=self.target.lock.calls,
            images=self.snapshots.summary(),
        )


def parse():
    p = argparse.ArgumentParser(
        allow_abbrev=False, description="AS2 · 输入目标描述，观察或现场确认后跟随"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--ui-test", action="store_true", help="离线测试窗口按钮与快捷键")
    p.add_argument("--width", "--window-width", type=int, help="窗口宽度，例如 720。默认自动适配桌面")
    mode.add_argument("--check", action="store_true", help="离线自检")
    mode.add_argument("--preview", action="store_true", help="只读跟随预演，默认模式")
    mode.add_argument("--live", action="store_true", help="实机低速跟随，默认手动 F 启动")
    p.add_argument(
        "--leg-filter",
        action="store_true",
        help="启用实验性关节模型排除，缺失时沿用静态过滤。默认只记录匹配",
    )
    p.add_argument(
        "--auto-follow",
        action="store_true",
        help="搭配 --live 使用，锁定目标且轨迹通过后自动起步，S 撤销",
    )
    low = p.add_mutually_exclusive_group()
    low.add_argument("--auto-low", action="store_true", help="实机自动跟随时初次自动切低速档，默认开启")
    low.add_argument("--manual-low", action="store_true", help="使用原手动切档，窗口按 L")
    p.add_argument(
        "--auto-search", action="store_true", help="目标出画后限角原地搜索，预演或实机自动跟随可用"
    )
    mode.add_argument("--audit-report", type=Path, help="离线复核 R6.21 直行和点群规则")
    p.add_argument("command", nargs="?", help="用引号括起的目标描述")
    p.add_argument("--command", dest="command_flag", help="也可以用这个选项填写描述")
    p.add_argument(
        "--save-images",
        action="store_true",
        help="预演保存最多24组图片与局部点云",
    )
    p.add_argument("--sdk-root", type=Path)
    p.add_argument("--interface", default="enp129s0")
    p.add_argument("--domain", type=int, default=0)
    p.add_argument("--device", default="0")
    dist = p.add_mutually_exclusive_group()
    dist.add_argument("--distance", type=float, default=1.8, help="机身中心距离 1.5～3.0 米")
    dist.add_argument("--front-gap", type=float, help="近距模式，机头到目标躯干估计间距 0.50～1.13 米")
    p.add_argument("--seconds", type=float, default=0.0, help="预演默认 30 秒，实机默认按 Q 结束")
    p.add_argument(
        "--brake-test",
        type=float,
        choices=BRAKE_SPEEDS,
        help="单次直行制动标定，搭配 --live --auto-follow，停车后不再自动起步",
    )
    p.add_argument(
        "--strict-100x10",
        action="store_true",
        default=True,
        help="实机和预演默认启用。同一三维点群每帧至少100点、连续10帧",
    )
    p.add_argument(
        "--max-forward",
        type=float,
        choices=FORWARD46,
        default=MAX_V,
        help="远距直行上限，默认 0.30，指定 0.60 启用追赶",
    )
    p.add_argument("--map-name", help="同一场地复用同名地图，支持中文、字母、数字、下划线和短横线")
    a = p.parse_args()
    if a.map_name is not None and not valid_place(a.map_name):
        p.error("场地名须为 1 到 64 个合法字符，不可用路径")
    if a.brake_test and a.max_forward != MAX_V:
        p.error("标定仅使用 --brake-test，不叠加 --max-forward")
    if a.auto_low and (not a.live or not a.auto_follow or a.brake_test):
        p.error("--auto-low 仅支持 --live --auto-follow，不能搭配制动标定")
    a.auto_low = bool(a.live and a.auto_follow and not a.brake_test and not a.manual_low)
    if a.auto_search and (
        a.brake_test or (a.live and not a.auto_follow) or a.ui_test or a.check or a.audit_report
    ):
        p.error("--auto-search 请配合 --preview 或 --live --auto-follow 使用，禁止与制动测试混用")
    if a.brake_test and (not a.live or not a.auto_follow or a.leg_filter):
        p.error("制动标定请使用 --live --auto-follow，不混用实验性腿部过滤")
    if a.auto_follow and not a.live:
        p.error("--auto-follow 仅可与 --live 同时使用")
    if a.save_images and (a.live or a.check or a.ui_test or a.audit_report):
        p.error("--save-images 仅支持只读预演。")
    a.preview = not a.live
    if a.preview:
        a.seconds = a.seconds or 30.0
    if a.command_flag is not None:
        if a.command is not None:
            p.error("目标描述只需填写一次。")
        a.command = a.command_flag
    if not 1.5 <= a.distance <= 3.0 or not 0 <= a.seconds <= 86400:
        p.error("距离或时长超出范围")
    if a.front_gap is not None:
        if not 0.5 <= a.front_gap <= 1.13:
            p.error("近距模式 --front-gap 仅支持 0.50 到 1.13 米")
        a.distance = round(a.front_gap + NOSE_M, 6)
    if not re.fullmatch("[A-Za-z0-9_.:-]{1,15}", a.interface) or not 0 <= a.domain <= 232:
        p.error("网络参数错误")
    a.mode = "follow" if a.live else "observe"
    a.state = "low"
    a.show = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if a.width is not None and not 320 <= a.width <= 3840:
        p.error("请将窗口宽度设为 320 到 3840 像素。")
    if a.ui_test and not a.show:
        p.error("窗口测试需要在本地桌面终端运行。")
    if a.audit_report:
        if a.command is not None:
            p.error("复算不使用跟随指令")
        return a
    if a.check or a.ui_test:
        if a.command:
            p.error("自检和窗口测试不接受目标指令。")
        return a
    if not sys.stdin.isatty():
        p.error("请在交互式终端运行。")
    if a.live and not a.show:
        p.error("真机模式需要本地桌面窗口。")
    if not os.environ.get("DASHSCOPE_API_KEY", "").strip():
        import getpass

        key = getpass.getpass("请输入本次 Qwen API Key（不回显，不写入文件） ").strip()
        if not key:
            p.error("需要 API Key 才能使用文字选人。")
        os.environ["DASHSCOPE_API_KEY"] = key
    if not a.command:
        a.command = input("输入目标描述，例如 跟随穿灰色上衣的女生 > ").strip()
    if not valid_command(a.command):
        p.error("请只填写跟随目标的描述。")
    return a


def session(a, cfg, vision, target):
    folder = ROOT / "runs" / ("AS2_R6_48_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out = folder / "report"
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(
        model="AS2",
        version="R6.48",
        max_abs_vz_mps=MAX_ABS_VZ,
        max_xy_feedback_mps=MAX_SPEED_XY,
        max_forward_command_mps=a.brake_test or a.max_forward,
        near_speed_mps=CLOSE_SPEED,
        pivot_rad_s=MAX_W,
        moving_rad_s=MOVING_W,
        brake_test=a.brake_test,
        study_only_near_far=[0.30, 0.90],
        auto_follow=a.auto_follow,
        auto_search=a.auto_search,
        auto_low=a.auto_low,
        leg_filter=a.leg_filter,
        confirm_frames=CONFIRM_FRAMES,
        low_cluster_floor_min=4,
        risk_rules="strict_100x10_all_sweeps",
        body_width_m=2 * LIMIT.half_width,
        required_passage_m=2 * SIDE,
        minimum_points_per_group=100,
        ordinary_near_height_m=POSITIVE_MIN,
        low_structure_review_m=POSITIVE_MIN,
        rgb_diagnostic_min_m=RGB_BRAKE_MIN,
        mode=a.mode,
        distance_goal_m=a.distance,
        continuous_until_exit=bool(a.live and not a.seconds),
        front_gap_target_m=a.front_gap,
        modeled_nose_m=NOSE_M,
        preview=a.preview,
        calibration_verified=False,
        selector=cfg["qwen"]["model"],
        interface=a.interface,
        domain=a.domain,
        network=host43.nic(a.interface),
        limits=LIMIT.parameters(),
        straight=dict(
            max_probe_m=PROBE,
            min_probe_m=0.40 if a.front_gap is not None else PROBE,
            max_front_from_center_m=round(FRONT, 3),
            half_width_m=SIDE,
        ),
    )
    tap = None
    print("输出目录", folder, flush=True)
    if not a.brake_test:
        print(
            f"速度上限  远距直行 {a.max_forward:.2f} m/s  近距 {CLOSE_SPEED:.2f} m/s  原地 {MAX_W:.2f} rad/s  行进转弯 {MOVING_W:.2f} rad/s",
            flush=True,
        )
    print(
        f"正向障碍点离地 ≥ {POSITIVE_MIN * 100:.0f} cm，左右检查范围为中心线各 {SIDE * 100:.0f} cm。机身宽度模型 37.8 cm，最小通行包络宽 42 cm。",
        flush=True,
    )
    try:
        if summary["network"].get("carrier") != 1 or summary["network"].get("has_ipv4") is False:
            raise RuntimeError("请核对 AS2 有线网卡与 IPv4 地址。")
        with (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan21") as pool,
            (out / "trace.jsonl").open("x", buffering=1) as log,
            contextlib.closing(panel6.Panel(a, out)) as panel,
        ):
            tap = Tap(a, cfg, vision, target, panel, log, out)
            tap.pool = pool
            site = Place(ROOT / "maps" / "as2", a.map_name or folder.name, folder.name)
            tap.bg = Background(site)
            print(
                "场地地图",
                site.folder,
                site.status,
                "绿色为本次已观测后方，灰紫为对齐的历史地标。",
                flush=True,
            )
            try:
                summary["capture"] = host43.record(a, out, tap)
            finally:
                tap.close47()
            print(
                "地图结果",
                site.status,
                "依据本次地图补足地面检查的帧数",
                tap.metrics["map_support47"],
                flush=True,
            )
    except BaseException as exc:
        summary["exception"] = type(exc).__name__
        raise
    finally:
        if tap:
            summary.update(tap.summary())
        sport = summary["sport"] = host43.loadmeta(out / "sport_summary.json")
        error = bool(
            sport.get("fault")
            or sport.get("stop_wait_incomplete")
            or sport.get("worker_error")
            or (a.live and not sport)
        )
        if error:
            print("运控反馈异常，请立即用遥控器确认机器狗已停稳。", flush=True)
        if a.show:
            with contextlib.suppress(cv2.error):
                cv2.destroyAllWindows()
        print(
            "帧数",
            summary.get("processed"),
            "选中",
            summary.get("selected", 0),
            "前进 / 转向 / 同时",
            *[summary.get(k, 0) for k in ("forward", "turn", "both")],
        )
        print(
            "计划",
            dict(summary.get("plans", {})),
            "运动调用 Move / StopMove",
            sport.get("move_count"),
            sport.get("stop_count"),
        )
        print(
            "竖直面拟合帧",
            summary.get("wall_fit_frames42", 0),
            "规划使用帧",
            summary.get("wall_used_frames42", 0),
            "小分支帧",
            summary.get("small_branch_frames42", 0),
            "突出物确认帧",
            summary.get("confirmed_branch_frames42", 0),
        )
        print(
            "框形变化保持",
            summary.get("box_shape41", 0),
            "单帧异常后接回",
            summary.get("box_return41", 0),
        )
        print(
            "连续轨迹帧",
            summary.get("linked40", 0),
            "其中初始外观低于门槛",
            summary.get("weak_initial40", 0),
            "近期外观更新帧",
            summary.get("appearance_updates40", 0),
        )
        print(
            "原站位范围内通过帧",
            summary.get("rear39_frames", 0),
            "重叠行人深度分离通过帧",
            summary.get("people39_pass", 0),
            "选人重试计划",
            summary.get("qwen_retries_scheduled39", 0),
        )
        print(
            "历史实测地面复核通过帧",
            summary.get("rear37_frames", 0),
            "双层测距恢复 / 未解决 / 其中存在近层",
            *[summary.get(k, 0) for k in ("depth37_accepted", "depth37_unresolved", "depth37_nearer")],
        )
        print(
            "关节覆盖帧 / 几何匹配点 / 左前格匹配点 / 启用过滤后的腿部点",
            *[
                summary.get(k, 0)
                for k in ("joint29_OK", "leg_matches29", "leg_left_cell29", "leg_removed29")
            ],
        )
        if a.live and a.auto_follow:
            print("自动启动次数", sport.get("sessions"), "实际停车原因", sport.get("stop_reasons"))
            print(
                "通信等待 / 复核后自动启动 / Move超时",
                sport.get("wait_fresh34"),
                sport.get("fresh_back34"),
                sport.get("move_timeout35"),
            )
            print(
                "侧后方地面复核通过帧",
                summary.get("rear34_frames", 0),
                "提前解码帧",
                summary.get("prefetched34", 0),
                "耗时中位数 / P95 / 最大值 ms",
                summary.get("age_p50_p95_max_ms"),
            )
        elif a.live:
            print(
                "可按 F 帧数",
                summary.get("start_allowed_frames", 0),
                "启动申请 / 界面拒绝",
                summary.get("start_sent", 0),
                summary.get("start_rejected", 0),
                "进程受理",
                sport.get("sessions"),
            )
        print(
            "边缘复核剔除点数",
            summary.get("rim_removed", 0),
            "边缘复核前相同轨迹会被挡的放行帧",
            summary.get("same_query_unblocked", 0),
        )
        print(
            "三维复核移除的占用格次",
            summary.get("reclassified_cells", 0),
            "跟随计划受阻帧 / 连续受阻段",
            summary.get("plans", {}).get("TRAJECTORY_BLOCKED", 0),
            summary.get("blocked_runs", 0),
        )
        print(
            "普通点群最大连续帧数",
            summary.get("max_streak", 0),
            "/",
            CONFIRM_FRAMES,
            "候选帧 / 满 10 帧确认 / 独立保护",
            summary.get("pending_frames", 0),
            summary.get("confirmed_frames", 0),
            summary.get("protect_frames", 0),
        )
        if a.strict_100x10:
            print(
                "100×10 地图帧 / 存在百点组的帧 / 单组最多点数",
                summary.get("strict32_usable", 0),
                summary.get("strict32_100pt_frames", 0),
                summary.get("strict32_max_points", 0),
            )
        print(
            "接收到计划的中位数 / P95 / 最大毫秒",
            summary.get("age_p50_p95_max_ms"),
            "超时帧",
            summary.get("expired_age", 0),
            "到时或时钟异常",
            summary.get("end_or_clock", 0),
        )
        if a.live:
            try:
                data = review(out)
                summary["live23"] = data
                summary["braking30"] = from_dir(out)
                print("制动统计（机身里程计估计）", summary["braking30"]["max_forward_m"])
                if a.brake_test:
                    print("完整制动标定段数", summary["braking30"]["completed_brake_samples"])
                    for item in summary["braking30"]["intervals"]:
                        print(
                            "停止原因",
                            item["reason"],
                            "最高指令",
                            item["max_cmd_x"],
                            "停车前里程计前向均速",
                            item["pre_stop_odom_forward_mps"],
                            "水平反馈峰值",
                            round(item["peak_feedback"], 3),
                            "停车请求后最大前移(m)",
                            item["max_forward_m"],
                        )
                print(
                    "跟随复核通过次数",
                    data["events"].get("FOLLOW", 0),
                    "SDK 返回成功的运动请求",
                    data["acknowledged_moves"],
                    "停车和撤销原因",
                    data["causes"],
                )
                print(
                    "相机新帧间隔超过 240 ms 的次数",
                    data["camera_gaps_over_240ms"],
                    "其中最长间隔 ms",
                    data["max_long_gap_ms"],
                )
            except Exception as exc:
                summary["diagnostic_error"] = type(exc).__name__
        bundle(folder, summary, tap.snapshots.files if tap else ())
    return 0 if summary.get("processed") and summary["capture"].get("finished") and not error else 1


def main():
    os.chdir(ROOT)
    cv2.setNumThreads(2)
    a = parse()
    if a.audit_report:
        from audit22 import review

        print(__import__("json").dumps(review(a.audit_report), ensure_ascii=False, indent=2))
        return 0
    if a.ui_test:
        return ui_test(a.width)
    cfg = settings()
    if a.check:
        from tests17 import check

        print("运行离线模拟测试，不连接 AS2、Qwen 或 GPU。", flush=True)
        return check()
    print(
        "所有雷达占用含下陷和制动区统一按每组 ≥100 点 × 连续 10 帧。薄杆、临时闯入和低矮障碍可能漏检。地面观测、跟随间距和运控检查独立。",
        flush=True,
    )
    if a.auto_search:
        print(
            "已开启出画搜索。实机可自行原地转向，近距每侧约25度，远距每侧约65度，最多24秒。S 取消，Q 退出。"
        )
    if a.front_gap is not None:
        print(
            f"机头至目标躯干估计间距 {a.front_gap:.2f} m，机身中心前向目标 {a.distance:.2f} m。无法保证脚部净距。"
        )
    if a.live:
        print(
            f"水平合速度反馈上限 {MAX_SPEED_XY:.2f} m/s，竖直反馈上限 {MAX_ABS_VZ:.2f} m/s，前进指令上限 {a.brake_test or a.max_forward:.2f} m/s。"
        )
        if a.brake_test:
            print(
                "单次直行制动标定。目标在机身前 2.5 米以上且居中时会自行起步。指令达到标定值的 95% 并保持半秒后发停车指令，0.60 档最长 3.2 秒，其余档最长 2 秒。任何停车后本轮结束，确认停稳再按 Q 保存。S 取消。"
            )
        elif a.auto_follow:
            print(
                "自动跟随已启用。识别到指定目标且轨迹通过时会自动起步，找回目标后也会自行继续。无需 F。"
                "请在启动前清场，备好遥控器。S 或空格取消，R 重新选人并授权自动跟随，Q 退出。",
                flush=True,
            )
        else:
            print("手动启动模式，核对目标后按 F。S 或空格撤销。", flush=True)
        if a.auto_low:
            print(
                "自动低速档已开启。首次获得有效跟随计划且停稳时，若需切档将自动请求一次，并读取档位确认。确认通过后可能自行起步。",
                flush=True,
            )
        else:
            print("出现 NEED_LOW 时在图像窗口按 L 切低速档。", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            host43.run_isolated(a, "check", Path(tmp))
            panel6.check(a, Path(tmp))
    else:
        print("只读跟随预演。不开运动客户端，PLAN 仅为建议速度。", flush=True)
    print(
        "开始前保持静止约 2 秒。Qwen 选人时会发送带编号的图像和描述。窗口 S 或空格停止，Q 退出，R 重选。",
        flush=True,
    )
    if a.save_images:
        print("报告将包含未打码的现场对照图，分享前请检查。", flush=True)
    nic = host43.nic(a.interface)
    if nic.get("carrier") != 1 or nic.get("has_ipv4") is False:
        print(
            f"网卡 {a.interface} 尚未接通或缺 IPv4。先运行 ip -4 addr show {a.interface} 核对之前的有线网络配置。"
        )
        return 2
    vision = vision_for(cfg, a.device)
    local43.configure(True)
    return session(a, cfg, vision, Target(cfg, a.command, preview=False))


if __name__ == "__main__":
    raise SystemExit(main())
