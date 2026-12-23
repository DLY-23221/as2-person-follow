"""AS2 R6.63. The default mode computes velocities without constructing a motion client."""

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
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))
import json
import local43

local43.configure(False)
import cv2
import numpy as np
import host43
import panel56 as panel6
from bundle6 import bundle
from link43 import latest, xyz
from pipeline62 import Latest, Background, FrameFlow, isolated
from fast59 import Timing, grid_record, reverse_reason, write_row
from place47 import Place, valid as valid_place
from continuity26 import Continuity, paused_packet
from brake30 import target_profile, from_dir
from limits6 import (
    MAX_W,
    MOVING_W,
    CLOSE_SPEED,
    NOSE_M,
    MAX_ABS_VZ,
    MAX_SPEED_XY,
    MAX_V,
    horizon46,
)
from follow56 import Follow
from reference63 import HeadCheck, hold_pose
from follow17 import Perception, cells, zero, LIMIT, FRONT, SIDE, PROBE
from camera62 import CLASSES
from person6 import settings
from person53 import Target
from semantic67 import notice
from drive56 import verified
from tune63 import NEAR_V_MPS, NEAR_W_RAD_S, DRIVE_W_RAD_S, PIVOT_W_RAD_S, FORWARD_PROFILES
from tune63 import REVERSE_SPEED, REVERSE_DISTANCE, REVERSE_PROBE, RECOVER_COS
from evidence19 import CONFIRM_FRAMES, blocking_causes
from review18 import Snapshots, evidence

from ui6 import Window, draw, ui_test
from field56 import cue, review
from vision45 import Vision45
from wire43 import emit
from core16 import POSITIVE_MIN, RGB_BRAKE_MIN


def vision_for(cfg, device, imgsz=None):
    if imgsz is not None:
        cfg["perception"]["imgsz"] = imgsz
    elif device == "cpu":
        cfg["perception"]["imgsz"] = 640
    else:
        cfg["perception"]["imgsz"] = 768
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


def paint_edges63(panel, pixels, tint):
    # Inclusive 3x3 edge squares, clipped just as cv2.rectangle clips them.
    if not len(pixels):
        return
    h, w = panel.shape[:2]
    x, y = pixels.T
    keep = (x >= -1) & (x <= w) & (y >= -1) & (y <= h)
    d = np.arange(-1, 2, dtype=np.int32)
    cols = np.clip(x[keep, None] + d, 0, w - 1)
    rows = np.clip(y[keep, None] + d, 0, h - 1)
    panel[rows[:, :, None], cols[:, None, :]] = tint


def draw_map(hud, row, last_map=None):
    o = row.get("nav50") or {}
    # The inherited PLAN panel is a baseline. Replace only its plan lines,
    # keep all actual SDK / feedback lines unchanged.
    if hud.shape[1] >= 1280:
        hud[351:428, 970:1280] = (31, 25, 19)
        hud[478:551, 970:1280] = (31, 25, 19)

        def label(y, msg, col=(230, 236, 227)):
            scale = min(0.74, 282 / max(1, cv2.getTextSize(msg, 0, 1.0, 2)[0][0]))
            cv2.putText(hud, msg, (978, y), 0, scale, col, 2, cv2.LINE_AA)

        label(
            383,
            "VISIBLE / HINT"
            if o.get("hint_route") and o.get("selected53")
            else "NO_FIX / HINT"
            if o.get("hint_route")
            else o.get("mode", "WAIT"),
            (154, 247, 151),
        )
        label(
            416,
            "R6.63   #"
            + str(o.get("seq", "-"))
            + ("  %.1fcm" % (100 * o["pass56_m"]) if o.get("pass56_m") else "  WAIT"),
        )
        if row.get("operator23") and row.get("follow6", {}).get("why") in (
            "PATH_BLOCKED",
            "TRAJECTORY_BLOCKED",
            "PROCESS_STALE",
            "UNKNOWN_GROUND",
        ):
            hud[351:399, 970:1280] = (31, 25, 19)
            label(383, row["operator23"], (45, 180, 255))
        label(507, "PLAN   x / y / yaw")
        label(540, "  ".join("%+.2f" % v for v in o.get("cmd", [0.0, 0.0, 0.0])))
    # Dedicated plot with its own timestamp. Do not draw a past route on newer cells.
    if row.get("relink54") and hud.shape[1] >= 1280:
        m = row["relink54"]
        hud[234:279, 970:1280] = (31, 25, 19)
        label(
            264,
            "ID %s > %s  %s" % (m["old"], m["candidate"], m["result"]),
            (30, 195, 255),
        )
    if row.get("seek57") and hud.shape[1] >= 1280:
        q = row["seek57"]
        if q.get("phase") not in ("TRACK", "LOCKED"):
            label(
                301,
                "FIND %s  %d deg" % (q["phase"], q.get("covered", 0)),
                (20, 203, 255),
            )
    panel = hud[313:647, 12:346]
    panel[:] = (39, 29, 17)

    def proj(points):
        xy = np.asarray(points).reshape(-1, 2)
        return np.rint([167, 248] - xy[:, ::-1] * 64).astype(np.int32)

    from layers60 import hud60

    if row.get("path", {}).get("status") == "SELF_REF_UNCERTAIN":
        text = "NO VERIFIED MAP"
        if last_map:
            hud60(panel, last_map, proj)
            paint_edges63(panel, proj(last_map["edges"]), (167, 155, 136))
            age = row["t_s"] - last_map["t_s"]
            text = f'HISTORY  #{last_map["seq"]}  {age:.1f}s OLD'
        cv2.rectangle(panel, (0, 0), (333, 52), (39, 29, 17), -1)
        for y, line in ((20, "MAP PAUSED / SELF CHECK"), (43, text)):
            cv2.putText(panel, line, (6, y), 0, .56, (42, 180, 255), 1, cv2.LINE_AA)
        return hud
    hud60(panel, row, proj)
    tint = (167, 155, 136) if o.get("memory") else (70, 155, 252)
    paint_edges63(panel, proj(o.get("edges", [])), tint)
    reviewed = "review63" in row.get("path", {}).get("evidence19", {}).get("geometry42", {})
    if o.get("live56") is False or reviewed:
        audit = row.get("path", {}).get("evidence19", {})
        geo = audit.get("geometry42", {})
        if geo:
            # A fit is not an occupancy decision. Show only actual wall
            # cells, with no interpolation across gaps or mixed cells.
            walls, pending, blocked = set(), set(), set()
            for group in audit["clusters"]:
                if group["kind42"] == "WALL":
                    layer = walls if group["decision"] == "CONFIRMED" else pending
                else:
                    layer = blocked
                layer.update(map(tuple, group["cells"]))
            for cells63, color in ((pending - blocked, (182,151,126)),
                                   (walls - blocked, (240,228,72))):
                if cells63:
                    paint_edges63(panel, proj(np.array(list(cells63)) * .05), color)
            text = ("CR " if reviewed else "") + f'W{len(geo["planes"])} C{geo["corners"]} K{geo.get("confirmed_corners63",0)}'
            cv2.putText(panel, text, (205 if reviewed else 226,20), 0, .48 if reviewed else .51, (240,228,72), 1, cv2.LINE_AA)
    for key, color in [
        ("trail", (218, 138, 220)),
        ("alternative", (222, 142, 109)),
        ("hint_route", (210, 142, 241)),
        ("route", (133, 237, 46)),
    ]:
        if o.get(key):
            cv2.polylines(panel, [proj(o[key])], False, color, 3)
    passage = o.get("passage65") or {}
    if passage.get("state") in ("PASSAGE_ALIGN","PASSAGE_CROSSING"):
        for name, point in zip("ABC",proj(passage["waypoints_m"])):
            x,y = map(int,point)
            cv2.circle(panel,(x,y),4,(255,210,90),-1)
            cv2.putText(panel,name,(x+5,y-3),0,.42,(255,210,90),1,cv2.LINE_AA)
    if passage.get("state"):
        cv2.putText(panel,passage["state"],(158,301),0,.42,(255,210,90),1,cv2.LINE_AA)
    if o.get("person"):
        cv2.circle(panel, tuple(proj([o["person"]])[0]), 6, (85, 240, 255), -1)
    cv2.rectangle(panel, (154, 222), (180, 274), (255, 232, 215), 1)
    for i, j in o.get("edge62", {}).get("tips", []):
        cv2.circle(
            panel, (round(167 - 3.2 * j), round(248 - 3.2 * i)), 2, (197, 135, 255), -1
        )
    cv2.arrowedLine(panel, (167, 259), (167, 230), (255, 255, 255), 2)
    cv2.putText(
        panel,
        ("R6.63  LIVE  #" if o.get("live56") else "R6.63  PREVIEW  #")
        + str(o.get("seq", "-")),
        (5, 20),
        0,
        0.53,
        (238, 238, 232),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel, o.get("mode", "WAIT"), (6, 301), 0, 0.53, (213, 255, 124), 1, cv2.LINE_AA
    )
    cv2.putText(
        panel, str(o.get("cmd", [])), (6, 325), 0, 0.50, (222, 241, 220), 1, cv2.LINE_AA
    )
    cv2.putText(
        panel,
        str(row.get("site47", "NO_MAP"))
        + "  "
        + str((row.get("rear58") or {}).get("covered", "-"))
        + "/" + str((row.get("rear58") or {}).get("checked_cells", "-")),
        (6, 42),
        0,
        0.5,
        (255, 242, 220),
        1,
        cv2.LINE_AA,
    )
    use = row.get("usage57") or {}
    legend = "LIVE  +  HIST" if use.get("rear_history") else "LIVE"
    if use.get("prior_walls") or use.get("prior_floor"):
        legend += "  +  PRIOR"
    if use:
        cv2.putText(panel, legend, (6, 278), 0, 0.46, (206, 243, 237), 1, cv2.LINE_AA)
    turn = o.get("turn61", {})
    if turn.get("reason") == "PIVOT":
        side = "LEFT" if turn["delta_rad"] > 0 else "RIGHT"
        cv2.putText(
            panel,
            "PLAN / TURN " + side,
            (6, 64),
            0,
            0.52,
            (95, 230, 247),
            1,
            cv2.LINE_AA,
        )
        h = turn["delta_rad"]
        cv2.arrowedLine(
            panel,
            (167, 248),
            (round(167 - 80 * np.sin(h)), round(248 - 80 * np.cos(h))),
            (95, 230, 247),
            2,
        )
    a = o.get("attempt60")
    if a:
        phase = a["phase"]
        if phase == "REAR_VETO":
            phase = (row.get("rear58") or {}).get("reason", phase)
        cv2.putText(
            panel,
            "RETREAT " + phase,
            (6, 64),
            0,
            0.52,
            (105, 225, 255),
            1,
            cv2.LINE_AA,
        )
    return hud


def compact_display63(age_ms, queue_ms, span_ms):
    # At 10 Hz a 140 ms plan leaves no slack before FRAME_MAX.
    return age_ms >= 125 or queue_ms >= 15 or (span_ms or 0) >= 225


def render47(frame, people, row, status, mode, overlay, seen, last_map=None):
    hud = draw(frame, people, row, status, mode, overlay=overlay)
    draw_map(hud, row, last_map)
    return hud, seen, status


class Tap:
    flow66 = None
    media = None

    def __init__(self, a, cfg, vision, target, panel, trace, out):
        self.a = a
        self.vision = vision
        self.target = target
        self.panel = panel
        self.trace = trace
        self.imgsz = cfg["perception"]["imgsz"]
        self.imgsz_fast = getattr(a, "imgsz_fast", None) or cfg["perception"].get("imgsz_fast", 512)
        self.prev_state = "LOST"
        self.brake_test = getattr(a, "brake_test", None)
        self.max_forward = getattr(a, "max_forward", MAX_V)
        self.planner = Follow(cfg, a.distance, self.brake_test, self.max_forward)
        from recovery57 import Search

        self.search = (
            Search(cfg, getattr(a, "search_step", False))
            if getattr(a, "auto_search", False)
            else None
        )
        self.continuity26 = Continuity()
        self.perception = Perception(out)
        self.wall_samples = None
        if getattr(a, "record_corners", False):
            from wall_samples63 import SessionSamples
            self.wall_samples = SessionSamples(out)
            self.perception.capture_walls63 = True
            print("全程点云仅保存到本机", self.wall_samples.folder, flush=True)
        elif getattr(a, "wall_samples", False):
            from wall_samples63 import WallSamples
            self.wall_samples = WallSamples(out, live=a.live)
            self.perception.capture_walls63 = True
            print("预演墙面点云仅保存到本机", self.wall_samples.folder, flush=True)
        self.perception.bank.head_check63 = HeadCheck(self.perception.bank)
        from map47 import Rolling
        self.perception.ground.online = Rolling(pose_only=True)
        self.perception.filter_legs = getattr(a, "leg_filter", False)
        if self.perception.filter_legs:
            from echoes63 import JointStrict63

            self.perception.strict32 = JointStrict63(filter_body=True)
        self.perception.strict32.corner_review = getattr(a, "corner_review", False)
        if not self.perception.filter_legs:
            # Joint packets are still recorded independently for offline diagnosis.
            # Do not compute a full 12-joint mask that this mode discards.
            from pipeline62 import RecordedOnly

            self.perception.joints = RecordedOnly()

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
        from layers60 import DisplayMap, Trace

        self.display_map = DisplayMap()
        self.trace60 = Trace()
        self.timing59 = Timing()
        from fast59 import Latency

        self.latency59 = Latency()
        self.total = 0
        self.prev = None
        self.counts = {
            key: Counter()
            for key in ["plans", "guard", "perception", "identity", "selection"]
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
        self.navlog = (out / "nav50.jsonl").open("x", buffering=1)
        self.navcounts = Counter()

    def action(self, op, seen=None):
        if self.done:
            return
        if op == "start" and getattr(self.a, "auto_follow", False):
            print("自动模式无需 F。S 取消后用 R 或新描述开始新任务。", flush=True)
            return
        if op in ("start", "low"):
            requested = bool(self.a.live and seen and self.panel.click(op, seen))
            reason = self.reason if self.a.live else "PREVIEW_ONLY"
            detail = (
                ""
                if not self.last_hit
                else f" X{self.last_hit[0]:+.2f} Y{self.last_hit[1]:+.2f}m"
            )
            key = "F" if op == "start" else "L"
            if requested:
                self.note = key + " sent for recheck"
                print(key, "已发出复核申请，等待独立进程确认。", flush=True)
            else:
                if reason in ("READY", "STABILIZING") and op == "start":
                    reason = "WAIT_STILL_OR_FRESH_FRAME"
                self.note = key + " rejected  |  " + reason + detail
                print(
                    key,
                    "未受理，原因",
                    reason,
                    detail,
                    "本次按键不会延后执行。",
                    flush=True,
                )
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
            self.search.reset()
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
                print(
                    "已开始新的自动跟随任务，选中且路径通过后可自行起步。S 撤销。",
                    flush=True,
                )
            else:
                print("已撤销上次授权，正在重新选人。", flush=True)

    def present_ready(self):
        # Main thread only. Consume the previous image before polling its age
        # or replacing the exact panel binding needed by manual controls.
        if not self.bg or self.bg.draw is None or not self.bg.draw.done():
            return
        hud, seen, status = self.bg.draw.result()
        self.bg.draw = None
        if not seen or seen != self.panel.displayed or seen["task"] != self.task:
            self.metrics["hud_superseded63"] += 1
            return
        age = time.monotonic() - seen["t"]
        if not 0 <= age <= .30:
            self.metrics["hud_expired63"] += 1
            return
        self.window.show(hud, seen, status)
        if self.media is not None:
            self.media.hud(seen, hud)
        self.metrics["hud_shown63"] += 1
        self.metrics["hud_over_200ms63"] += int(age > .20)

    def input(self):
        if self.window:
            self.present_ready()
            was = self.window.stale
            self.window.poll()
            if self.window.stale and not was:
                self.metrics["display_expired62"] += 1
                import ui6

                cv2.imshow(
                    ui6.TITLE,
                    ui6.message(
                        self.window.mode,
                        "DISPLAY STALE  >300 ms",
                        "No fresh display. Check the drive status in the terminal.",
                        "S cancel    /    Q quit",
                    ),
                )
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
                word in ("start", "f", "low", "l", "go", "turn", "rear-ok")
                or word.startswith("pick")
                or not valid_command(line)
            ):
                print(
                    "F 和 L 请在图像窗口按。终端可输入新描述、stop、r 或 quit。",
                    flush=True,
                )
            else:
                self.action(line)

    def close47(self):
        try:
            self.close_sensors()
            self.metrics.update({"nav50_" + k: v for k, v in self.navcounts.items()})
            print("R6.63 同帧规划", dict(self.navcounts))
        finally:
            self.navlog.close()
            if getattr(self.a, "record_corners", False):
                samples = self.wall_samples
                samples.close()
                self.metrics["wall_samples63"] = samples.saved
                self.metrics["wall_save_errors63"] = samples.failed
                self.metrics["wall_skipped63"] = samples.skipped
                print("点云记录成功、写入失败、队列满跳过", samples.saved,
                      samples.failed, samples.skipped, flush=True)

    def close_sensors(self):
        if self.reader:
            self.reader.close()
            self.metrics["raw_prefetched62"] = self.reader.paired
            self.metrics["pair_replaced47"] = self.reader.overwritten
        if self.bg:
            self.bg.close()
            self.metrics["log_peak62"] = self.bg.peak
            self.metrics["archive_skipped47"] = self.bg.skipped

    def detector_size63(self):
        fast_state = self.prev_state in ("TRACK", "REVIEW", "PARTIAL", "CONFIRM", "REBOUND")
        requery = self.search and getattr(self.search, "requery", False)
        return self.imgsz if requery or not fast_state else self.imgsz_fast

    def poll(self, fds, start, end):
        if self.done:
            return
        self.panel.receive()
        self.input()
        if self.done:
            return
        queue47 = 0.0
        ticket = None
        detector_wait = None
        if self.bg:
            if self.reader is None:
                gpu = isinstance(self.vision, Vision45) and self.vision.device != "cpu"
                self.reader = Latest(fds, self.perception.prepare,
                                     detect=self.vision.detect63 if gpu else None,
                                     size=self.detector_size63)
            # Wait in the handoff itself. A ready pair no longer has to go
            # through a second window poll before computation starts.
            item = self.reader.take(timeout=.003)
            if item is None:
                return
            pair, frame, job, acquired, decoded = item[:5]
            if len(item) > 5:
                ticket = item[5]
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
            job = (
                self.pool.submit(self.perception.prepare, raw, stamp, seq, tc)
                if self.pool
                else None
            )
            cached, self.prefetch34 = self.prefetch34, None
            hit = bool(
                cached and cached[0] == (seq, rx, tc, stamp) and cached[1] == jpg
            )
            if hit:
                frame = cached[2].result()
            else:
                if cached:
                    cached[2].cancel()
                frame = cv2.imdecode(
                    np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR
                )
        self.metrics["skipped_sequences"] += max(0, seq - self.last - 1)
        self.last = seq
        if hit:
            self.metrics["prefetched34"] += 1
        if frame is None or frame.shape != (1080, 1920, 3):
            raise RuntimeError("RGB_SIZE_CHANGED")
        use_imgsz = self.detector_size63()
        r = dict(
            seq=seq,
            task=self.task,
            stamp_ns=stamp,
            t_s=round(tc - start, 6),
            gap_ms=round((rx - tc) * 1000, 4),
            imgsz=use_imgsz,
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
            self.present_ready()

        try:
            if isinstance(self.vision, Vision45):
                if self.flow66 is not None:
                    self.flow66.start(frame)
                detection = None
                if ticket is not None:
                    started = time.monotonic()
                    detection = self.reader.prediction(ticket, frame, use_imgsz)
                    detector_wait = round(1000 * (time.monotonic() - started), 3)
                    self.metrics["detector_resize63"] += int(ticket[0] != use_imgsz)
                # Do not count the same cached embedding as three recovery votes.
                r["fresh_reid63"] = self.prev_state in ("LOST", "CONFIRM", "UNCERTAIN", "REBOUND")
                people = self.vision(frame, on_segments=launch if job is not None else None,
                                     imgsz=use_imgsz if job is not None else None,
                                     force_reid=r["fresh_reid63"], detected63=detection)
                if self.vision.tracking_error66:
                    r["tracking_error66"] = dict(self.vision.tracking_error66,seq=seq)
                    self.metrics["tracker_resets66"] += 1
                    print("跟踪矩阵异常，暂停并重新确认身份", r["tracking_error66"], flush=True)
            else:
                people = self.vision(frame)
            if self.search:
                self.target.auto57 = True
                self.target.next_view57 = self.search.requery
                self.search.requery = False
            target = self.target.update(
                r, frame, self.vision, people, xyz(raw, stamp), tc
            )
            notice(r)
            verdict = r.get("qwen_recover63")
            if verdict and verdict["result"] != "PENDING":
                self.metrics["recover63_" + verdict["result"]] += 1
                if verdict["result"] != "EXPIRED":
                    print("Qwen 找回", verdict, flush=True)
            if (r.get("selection67", {}).get("event") or {}).get("retry_after_s"):
                self.metrics["qwen_retries_scheduled39"] += 1
            self.continuity26.inspect(r)
            link = (r.get("identity") or {}).get("trajectory40") or {}
            self.metrics["box_shape41"] += int(
                bool(link.get("used") and link.get("shape41"))
            )
            self.metrics["box_return41"] += int(bool(link.get("restored41")))
            self.metrics["linked40"] += int(bool(link.get("used")))
            self.metrics["weak_initial40"] += int(
                bool(link.get("used") and link.get("weak_initial"))
            )
            self.metrics["appearance_updates40"] += int(
                bool(link.get("recent_updated"))
            )
            identity.set_result((r, target))
        finally:
            if not identity.done():
                identity.cancel()
        self.metrics["overlap_rechecked26"] += int(bool(r.get("scene26")))
        self.prev_state = r.get("state", "LOST")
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
                    raw,
                    stamp,
                    tc,
                    self.vision.segments,
                    seq=seq,
                    row=r,
                    target=target,
                    ready=ready,
                )
            )
        except ValueError as exc:
            self.perception.evidence.reset()
            pose = None
            if str(exc) == "SELF_REF_UNCERTAIN":
                pose = hold_pose(self.perception.ground, getattr(exc, "state", None),
                                 getattr(exc, "imu_error", 1.), seq, tc, stamp)
            if pose is not None or str(exc) == "WAIT_STATE_SYNC":
                self.perception.ground.interrupt()
            else:
                self.perception.ground.break_history()
            if self.perception.strict32 is not None:
                self.perception.strict32.reset()
            issue = str(exc)
            if isinstance(exc, np.linalg.LinAlgError):
                issue = "GEOMETRY_NUMERIC"
                r["geometry_error66"] = host43.exception_site(exc, seq)
                self.metrics["geometry_errors66"] += 1
            ref45 = getattr(exc, "reference45", {})
            if pose is not None:
                ref45["pose_only63"] = pose
            if not ref45 and ready is not None and ready[:2] == (seq, stamp):
                from core16 import reference_stats

                # Same prepared scan even if another stage failed first.
                ref45 = reference_stats(*ready[5][5:7])
            if issue == "SELF_REF_UNCERTAIN":
                self.metrics["self_ref_failed45"] += 1
                for reason in ref45.get("anchor_failed45", []):
                    self.metrics["self_ref45_" + reason] += 1
        r["geometry_ms"] = round((time.monotonic() - before) * 1000, 2)
        if "start" in marks:
            r["scan_worker_ms64"] = round(1000 * (time.monotonic() - marks["start"]), 3)
        clock_note = dict(self.perception.states.clock.note)
        r["path"] = dict(status=issue or "OK", clock20=clock_note, **ref45)
        self.metrics["clock_rate_frames"] += int(
            clock_note.get("mode") == "SHARED_RATE"
        )
        if g:
            joint = g.diag.get("joint29", {})
            self.metrics["joint29_" + joint.get("status", "UNKNOWN")] += 1
            self.metrics["leg_matches29"] += int(joint.get("matches", 0))
            self.metrics["leg_left_cell29"] += int(joint.get("left_cell", 0))
            self.metrics["leg_removed29"] += int(g.diag.get("leg", 0))
            r["path"].update(g.diag, twist=g.twist)

        tstrips = time.monotonic()
        if g and ready is not None:
            from recovery57 import observe

            r["side63"] = self.a.allow_sidestep
            r["strips57"] = observe(g, ready[2], defer_rear=True,
                                    defer_front=True, sides=r["side63"])
            r["back57"] = self.a.allow_reverse
            r["trail58"] = self.a.rear_trail
        thints = time.monotonic()
        if g and self.bg:
            r["place57"] = self.bg.place.hints(g, compact=True)
        if self.a.live:
            self.panel.receive()
            s57 = self.panel.screen
            if (s57.get("auto_task") == r["task"]
                    and 0 <= time.monotonic() - s57["t"] <= .18 and s57["seq"] < seq):
                for name in ("inactive_leg63", "reverse_replan63", "reverse_hold63"):
                    if s57.get(name):
                        r[name] = s57[name]
            if (
                s57.get("active")
                and s57.get("moving57")
                and s57.get("session57") == [r["task"], r.get("target_id")]
                and 0 <= time.monotonic() - s57["t"] <= 0.18
                and s57["seq"] < seq
            ):
                r["applied57"] = s57["cmd"][0]
                if not s57["cmd"][0] and not s57["cmd"][1]:
                    r["applied_turn61"] = s57["cmd"][2]

        tgrid = time.monotonic()

        def plan_one():
            started = time.perf_counter()
            p = self.planner.step(r, g, issue, search=self.search)
            return p, round((time.perf_counter() - started) * 1000, 3)

        # The planner exclusively owns mutable controller state. No speculative
        # control. Only read immutable arrays for diagnostics in parallel.
        if g:
            r["map17"] = grid_record(g, cells)
        tplan = time.monotonic()
        p, cost47 = plan_one()
        if not p.get("valid"):
            nav = r.get("nav50", {})
            reason = (r.get("rear58") or {}).get("reason")
            phase = (nav.get("attempt60") or {}).get("phase")
            p["blocked63"] = (r["sweep17"].get("blocked_stage")
                              or (reason if reason not in ("SUPPORTED", "DIRECT") else None)
                              or ((nav.get("edge62") or {}).get("exit") if phase == "SWEEP_VETO" else None)
                              or (nav.get("mode") if p.get("why") == "PATH_BLOCKED" else p.get("why")))
        self.planning47.append(cost47)
        if r["sweep17"].get("recovery48"):
            self.metrics["plan48_" + r["sweep17"]["recovery48"]] += 1
        if r["sweep17"].get("supported47"):
            self.metrics["map_support47"] += 1
        if r["sweep17"].get("small_turn47"):
            self.metrics["small_turn47"] += 1
        info = r["path"].get("map47") or {}
        self.metrics["map_velocity_vote63"] += int(bool(info.get("velocity_vote63")))
        self.metrics["map_pose_jump63"] += int(info.get("reset") == "POSE_JUMP")
        if info.get("bridge"):
            self.metrics["map_bridge47"] += 1
        if info.get("settled"):
            self.metrics["map_settle47"] += 1
        paused_packet(r, p, issue)
        if p.get("corridor38"):
            self.metrics["route38_" + p["corridor38"]["kind"]] += 1
        self.metrics["pivot46_frames"] += int(bool(p.get("pivot46")))
        self.metrics["velocity46_frames"] += int(bool(r.get("motion46")))
        self.metrics["velocity46_above_cap"] += int(
            r.get("motion46", {}).get("limited", False)
        )
        self.metrics["return46_frames"] += int(
            r.get("identity", {}).get("trajectory40", {}).get("restored46", False)
        )
        self.metrics["rear45_frames"] += int(bool(r["sweep17"].get("rear45")))
        self.metrics["rear39_frames"] += int(bool(r["sweep17"].get("rear39")))
        self.metrics["people39_pass"] += int(
            r.get("people39", {}).get("result") == "DISTINCT"
        )
        self.metrics["rear34_frames"] += int(bool(r["sweep17"].get("rear34")))
        self.metrics["rear37_frames"] += int(bool(r["sweep17"].get("rear37")))
        self.metrics["depth37_accepted"] += int(
            r.get("review37") == "SHARED_BACKGROUND" and r.get("status") == "OK"
        )
        self.metrics["depth37_nearer"] += int(r.get("review37") == "NEARER_LAYER")
        if r.get("review63"):
            self.metrics["depth63_" + r["review63"]] += 1
        self.metrics["depth37_unresolved"] += int(r.get("status") == "TWO_LAYERS")
        self.metrics["support24_frames"] += int(bool(r["sweep17"].get("support24")))
        tinput = time.monotonic()
        self.input()
        if self.done or self.task != r["task"]:
            return
        age = time.monotonic() - tc
        r["rx_to_result_ms"] = round(age * 1000, 2)
        ended = time.monotonic() >= end
        r["timing21"] = dict(
            jpeg_prefetch34=hit,
            plan_ms47=cost47,
            gc_ms59=self.timing59.delta(),
            gc_full59=self.timing59.full,
            strips_ms59=round((thints - tstrips) * 1000, 3),
            hints_panel_ms59=round((tgrid - thints) * 1000, 3),
            grid_ms59=round((tplan - tgrid) * 1000, 3),
            input_ms59=round((tc + age - tinput) * 1000, 3),
            decode_ms59=round((decoded - acquired) * 1000, 3) if self.bg else None,
            matching62=bool(self.bg and getattr(self.bg.place, "matching62", False)),
            raw_ms59=ready[6] if ready is not None else None,
            queue_ms47=round(queue47, 3),
            reader_lag_ms47=round(1000 * (acquired - rx), 3) if self.bg else None,
            parallel_window34_ms=round(
                1000 * max(0, before - marks.get("start", before)), 3
            ),
            pick_ms=round(1000 * (picked - tc), 3),
            after_pair_ms=round(1000 * (picked - rx), 3),
            vision_and_target_ms=round(1000 * (before - picked), 3),
            yolo_ms=getattr(self.vision, "last_yolo_ms", None),
            detector_wait_ms63=detector_wait,
            map_build_ms63=r["path"].get("map_build_ms47"),
            cluster_ms63=r["path"].get("cluster_ms63"),
            native_available64=bool(getattr(self.perception.strict32, "native64", False)),
            support_ms63=r["path"].get("support_ms63"),
            reid_ms=getattr(self.vision, "last_reid_ms", None),
            mot_ms=getattr(self.vision, "last_mot_ms", None),
            flow_wait_ms66=self.flow66.wait_ms if self.flow66 else None,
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
                and verified(
                    dict(p, t=tc),
                    self.brake_test,
                    self.search is not None,
                    self.max_forward,
                )
            )
            self.metrics["expired_age" if age > 0.18 else "end_or_clock"] += 1
            pure_overrun = (not ended) and age > 0.18 and issue is None
            # A pure processing overrun already integrated this scan into the
            # 100x10 confirmation and rear/ground history. Keep that fresh state
            # and only drop the late command, so recovery does not restart the
            # ten-frame obstacle confirmation inside the same dense scene.
            # Sensor/geometry failures and shutdown still reset everything.
            if not pure_overrun and self.perception.strict32 is not None:
                self.perception.strict32.reset()
            r["timing21"]["kept_route63"] = self.planner.expire63(p, pure=pure_overrun)
            self.metrics["stale_route_kept63"] += int(r["timing21"]["kept_route63"])
            if not pure_overrun:
                self.perception.evidence.reset()
                self.perception.ground.interrupt()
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
        # Dispatch the checked plan before any stats, terminal I/O, or images.
        sent = p if self.a.live else zero(dict(p), "PREVIEW_ONLY")
        tpush = time.monotonic()
        r["timing21"]["to_send_ms59"] = round((tpush - tc) * 1000, 3)
        s = self.panel.push(sent, tc)
        r["timing21"]["ack34_ms"] = round(1000 * (time.monotonic() - tpush), 3)
        self.latency59.add(r, tc)
        if self.media is not None:
            # Reuse the already paired, unmodified camera JPEG after dispatch.
            self.media.camera(seq, tc, jpg)
        tm = r["timing21"]
        if tm.get("matching62"):
            self.metrics["during_match62"] += 1
        if (tm.get("since_prev_scan_ms59") or 0) > 240:
            self.metrics[
                "late_matching62" if tm.get("matching62") else "late_no_match62"
            ] += 1
        nav = r["nav50"]
        nav["proposed56"] = nav["cmd"]
        nav["cmd"] = list(p["cmd"])
        nav["live56"] = self.a.live
        nav["pass56_m"] = (
            p.get("corridor38", {}).get("width_m", p.get("proof57", {}).get("width"))
            if p.get("valid")
            else None
        )
        nav["planner_mode56"] = nav["mode"]
        if r.get("edge60"):
            self.metrics["edge60"] += 1
        nav["rear_decision59"] = reverse_reason(r, p)
        self.metrics["rear_decision59_" + nav["rear_decision59"]] += 1
        if not p["valid"] or "search43" in p or not any(p["cmd"]):
            nav["mode"] = p["why"]
        if not p["valid"]:
            self.planner.nav.local.prev[:] = 0
        if p.get("action57"):
            nav["mode"] = p["why"]
        self.navcounts[nav["mode"]] += 1
        if r.get("usage57", {}).get("rear_supported"):
            self.metrics["rear_nav57"] += 1
        if r.get("strips57", {}).get("rear", {}).get("clear"):
            self.metrics["rear_coverage57"] += 1
        if r.get("full57"):
            self.metrics["full57_" + r["full57"]["result"]] += 1
        if nav.get("stall57"):
            self.metrics["stall57"] += 1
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
        r["study30"] = None if "action57" in p else target_profile(p)
        for name in ("usage57", "seek57", "full57", "strips57", "recovery57"):
            if r.get(name):
                nav[name] = r[name]
        if p.get("action57"):
            nav["mode"] = p["why"]
        if r.get("rear58"):
            info58 = nav["rear58"] = r["rear58"]
            self.metrics["rear58_" + info58["reason"]] += 1
            self.metrics["rear_map_queries63"] += int(bool(info58.get("coverage_query63")))
            self.metrics["rear_locked_frames63"] += int(bool(info58.get("locked63")))
            self.metrics["reverse_plans58"] += int(p["valid"] and p["cmd"][0] < 0)
            if self.a.allow_reverse and info58["reason"] != getattr(
                self, "last58", None
            ):
                print(
                    "REAR58",
                    info58["reason"],
                    "map",
                    info58.get("covered", "-"),
                    "of", info58.get("checked_cells", "-"),
                    "plan",
                    p["why"],
                    flush=True,
                )
                self.last58 = info58["reason"]
        token = (r.get("seek57") or {}).get("phase")
        if token and token != getattr(self, "prev57", None):
            print("SEARCH", token, "plan", p["why"], flush=True)
        self.prev57 = token
        self.metrics["rear_ground30_frames"] += int(
            bool(r["sweep17"].get("rear_ground30"))
        )
        self.metrics["peripheral30_frames"] += int(
            "WEAK_PERIPHERAL30" in r.get("scene26", [])
        )
        # At most one immutable JPEG. Never advance tracking or state history
        # on a speculative frame. Re-read the latest pair on the next cycle.
        if self.bg:
            self.bg.log(self.navlog, nav)
        else:
            self.navlog.write(
                json.dumps(nav, separators=(",", ":"), allow_nan=False) + "\n"
            )
        if self.wall_samples is not None:
            self.wall_samples.add(g, seq, tc)
            self.metrics["wall_samples63"] = self.wall_samples.saved
            self.metrics["wall_save_errors63"] = self.wall_samples.failed
        overlay = evidence(r, g.local if g else None, self.vision.segments)
        if self.bg:
            self.bg.record(g)
            r["site47"] = self.bg.place.status
            last = self.bg.place.last60
            r["match60"] = dict(
                name=self.bg.place.name,
                result=last.get("result"),
                candidates=len(last.get("candidates", [])),
                best=last.get("best"),
            )
            r["walk60"] = self.trace60.project(r)
            if self.bg.place.status != getattr(self, "last_site57", None):
                print("MAP57", self.bg.place.status, self.bg.place.name, flush=True)
                self.last_site57 = self.bg.place.status
            r["old_landmarks47"] = self.bg.place.overlay(g)
        if self.pool is not None and not self.bg and not ended:
            nxt = latest(fds, seq)
            if nxt and nxt[0] > seq:
                self.prefetch34 = (
                    nxt[:4],
                    nxt[4],
                    self.pool.submit(
                        cv2.imdecode,
                        np.frombuffer(nxt[4], dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    ),
                )
        self.reason = s["why"]
        self.last_hit = (
            r.get("sweep17", {}).get("hit_xy_m")
            if p["why"] == "TRAJECTORY_BLOCKED"
            else None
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
        self.present_ready()
        # Never throttle input polling, plans, evidence or the display watchdog.
        # Drop at most one redraw, and only if the displayed scan can cover
        # another nominal 100 ms interval plus 20 ms for rendering.
        compact = bool(self.bg and self.window and not self.snapshots.enabled
                       and compact_display63(tm["to_send_ms59"], queue47,
                                             tm.get("since_prev_scan_ms59")))
        seen = self.window.seen if self.window else None
        can_skip = bool(seen and seen.get("task") == self.task
                        and 0 <= time.monotonic() - seen["t"] < .18)
        skip_draw = (
            self.window
            and ((compact and can_skip) or (not self.bg and age >= .14))
            and not self.snapshots.enabled
            and not getattr(self, "skipped_ui34", False)
            and p["valid"]
            and s.get("active")
            and not s.get("notice")
            and self.prev is not None
            and self.prev[:2] == (p["why"], s["why"])
        )
        self.skipped_ui34 = bool(skip_draw)
        r["timing21"]["skip_ui34"] = bool(skip_draw)
        tm["compact_display63"] = compact
        if skip_draw:
            self.metrics["ui_skipped34"] += 1
        last_map = self.display_map.update(r)
        ui_started = time.monotonic()
        if self.bg and self.window and not self.snapshots.enabled:
            if self.bg.draw is None and not skip_draw:
                self.bg.draw = self.bg.renderer.submit(
                    render47,
                    frame,
                    people,
                    dict(r, compact_display63=compact),
                    s,
                    self.a.mode,
                    overlay,
                    self.panel.displayed,
                    last_map,
                )
            else:
                self.metrics["hud_coalesced47"] += 1
        elif (self.window and not skip_draw) or self.snapshots.enabled:
            hud = draw(frame, people, r, s, self.a.mode, overlay=overlay)
            draw_map(hud, r, last_map)
            self.snapshots.add(r, hud, ready)
            if self.window:
                self.window.show(hud, self.panel.displayed, s)
                if self.media is not None:
                    self.media.hud(self.panel.displayed, hud)
        r["timing21"]["display_save34_ms"] = round(
            (time.monotonic() - ui_started) * 1000, 3
        )
        if "rgb18" in r:
            self.metrics["blocked_" + r["rgb18"]["state"]] += 1
        self.total += 1
        for key, val in zip(
            self.counts,
            [p["why"], s["why"], issue or "OK", r["identity_check"], r["state"]],
        ):
            self.counts[key][val] += 1
        self.metrics["selected"] += int(r["target_id"] is not None)
        if r.get("relink54"):
            self.metrics["relink54_" + r["relink54"]["result"]] += 1
        if r.get("resume55"):
            self.metrics["resume55_" + r["resume55"].get("result", "REVIEW")] += 1
        if r.get("visual53"):
            self.metrics["visual53_" + r["visual53"]["result"]] += 1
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
        streak = max(
            (q["count"] for q in audit.get("clusters", []) if not q["protect"]),
            default=0,
        )
        self.metrics["max_streak"] = max(self.metrics["max_streak"], streak)
        if r.get("path", {}).get("strict32"):
            self.metrics["strict32_usable"] += 1
            self.metrics["strict32_max_points"] = max(
                self.metrics["strict32_max_points"], audit["max_points"]
            )
            self.metrics["strict32_100pt_frames"] += int(bool(audit["clusters"]))
        geo = audit.get("geometry42", {})
        if "review63" in geo:
            edge = audit.get("range64",{})
            self.metrics["ring_frames64"] += int(edge.get("source")=="ring")
            self.metrics["edge_points64"] += edge.get("edge_points",0)
            self.metrics["parallax_points64"] += edge.get("parallax",0)
            self.metrics["ray_checks64"] += edge.get("ray_checks",0)
            self.metrics["ray_freed64"] += len(edge.get("ray_free64",()))
            self.metrics["corner_review_frames63"] += 1
            self.metrics["corner_paired_points63"] += geo["review63"]["paired"]
            self.metrics["corner_outside_points63"] += geo["review63"]["outside"]
            self.metrics["corner_review_search_frames63"] += int(bool(r.get("seek57")))
        self.metrics["corner_retry63"] += geo.get("corner_retry63", 0)
        self.metrics["echo_cells63"] += sum(len(g.get("echo63", ())) for g in audit.get("clusters", ()))
        self.metrics["wall_fit_frames42"] += int(bool(geo.get("planes")))
        self.metrics["corner_frames63"] += int(bool(geo.get("corners")))
        self.metrics["confirmed_corner_frames63"] += int(bool(geo.get("confirmed_corners63")))
        self.metrics["layer_corner_frames63"] += int(bool(geo.get("layer_corners63")))
        self.metrics["spatial_refit_frames63"] += int(any(
            m.get("spatial_refit63") for m in geo.get("planes", ())))
        self.metrics["wall_used_frames42"] += int(
            bool(r["sweep17"].get("wall_cells42"))
        )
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
            from echoes63 import log_near
            r = dict(r, path=log_near(r["path"]))
        self.metrics["low_reference_review29_frames"] += int(
            any(
                x.get("risk22", {}).get("low_reference_review29")
                for x in audit.get("clusters", [])
            )
        )
        r.pop("old_landmarks47", None)
        if self.bg:
            self.bg.log(self.trace, r)
        else:
            write_row(self.trace, dict(r))
        if msg != self.prev or self.total % 12 == 0:
            print(
                f"#{seq}  NAV56={(r.get('nav50') or {}).get('mode', 'WAIT')}   {r['state']} ID={r['target_id']}  d={r.get('range_m', '--')}m  CTRL56={p['why']} {p['cmd']}  AS2={s['why']}  F={'ok' if s.get('can_start') else '-'}  hit_xy={self.last_hit}  group={streak}/{CONFIRM_FRAMES}  cause={source}  MAP={issue or 'OK'}  {r['rx_to_result_ms']}ms",
                flush=True,
            )
            if p.get("pivot46"):
                print(
                    "PIVOT46  原地调整方向，逐帧重检", p["cmd"][2], "rad/s", flush=True
                )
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
                    [
                        (q.get("track"), q["relation"], q.get("x_m"))
                        for q in detail["others"]
                    ],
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
                print(
                    "单次标定中断",
                    s.get("trial_outcome"),
                    "确认停稳后按 Q 保存",
                    flush=True,
                )
            if r.get("api_error") and r["state"] != "RETRY_WAIT":
                print("选人接口", r["api_error"], "可按 R 重选。", flush=True)
        self.prev = msg

    def summary(self):
        return dict(
            processed=self.total,
            plan_p50_p95_ms47=np.percentile(self.planning47, [50, 95]).round(3).tolist()
            if self.planning47
            else [],
            latency59=self.latency59.report(),
            queue_p50_p95_ms47=np.percentile(self.age47, [50, 95]).round(3).tolist()
            if self.age47
            else [],
            site47=dict(
                name=self.bg.place.name,
                sessions=self.bg.place.sessions,
                source57=self.bg.place.source,
                attempts57=self.bg.place.trials,
                deferred63=self.bg.place.deferred63,
                checks60=self.bg.place.audit60,
                error=self.bg.error,
            )
            if self.bg
            else None,
            age_p50_p95_max_ms=np.percentile(self.ages, [50, 95, 100]).round(2).tolist()
            if self.ages
            else [],
            wait_p50_p95_max_ms=np.percentile(self.waits, [50, 95, 100])
            .round(2)
            .tolist()
            if self.waits
            else [],
            **self.counts,
            **self.metrics,
            qwen_requests=self.target.lock.calls,
            images=self.snapshots.summary(),
        )


def parse():
    p = argparse.ArgumentParser(
        allow_abbrev=False, description="AS2 R6.63 · 同帧 42 cm 走廊检查与跟随"
    )
    p.set_defaults(
        live=False,
        auto_low=False,
        manual_low=False,
        auto_follow=False,
        auto_search=False,
        audit_report=None,
        check=False,
        ui_test=False,
        brake_test=None,
        distance=1.8,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true", help="只读预演")
    mode.add_argument(
        "--live", action="store_true", help="实机低速跟随，默认窗口 F 启动"
    )
    p.add_argument(
        "--auto-follow", action="store_true", help="实机确认目标和通行路线后自动起步"
    )
    p.add_argument(
        "--auto-search", action="store_true", help="新任务和丢失时逐段检查并转向搜索"
    )
    p.add_argument("--no-qwen-recover", action="store_true",
                   help="丢失后仅本地找回，不向 Qwen 提交参考和候选截图")
    gear = p.add_mutually_exclusive_group()
    gear.add_argument("--auto-low", action="store_true")
    gear.add_argument("--manual-low", action="store_true")
    p.add_argument("--width", "--window-width", type=int, help="窗口宽度")
    p.add_argument("--leg-filter", action="store_true", help="沿用实验性关节过滤")
    p.add_argument("--corner-review", action="store_true",
                   help="用试验性墙角和扫描线复核构建跟随、避障与搜索共用的占用地图")
    recording = p.add_mutually_exclusive_group()
    from media66 import interval
    p.add_argument("--record-media", action="store_true",
                   help="仅本机保存第一视角视频、跟随界面和回放网页截图，结束后生成动图")
    p.add_argument("--shot-every", type=interval, default=3.,
                   help="跟随界面和地图网页截图间隔，单位秒，默认 3")
    recording.add_argument("--record-corners", action="store_true",
                           help="全程异步记录本机点云，供离线对照，不改变避障算法")
    recording.add_argument("--wall-samples", action="store_true",
                           help="预演时在本机保存最多150帧墙面拟合输入，不写入报告包")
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
    p.add_argument(
        "--imgsz",
        type=int,
        default=None,
        choices=[480, 512, 640, 768, 960],
        help="YOLO 推理输入边长。GPU 默认 768（CPU 640）；实测 960 在搜索阶段会触发 PROCESS_STALE 停车。",
    )
    p.add_argument(
        "--imgsz-fast",
        type=int,
        default=None,
        help="稳定跟踪(TRACK/REVIEW/PARTIAL/CONFIRM/REBOUND)时使用的低分辨率边长，默认 512；丢失或搜索时自动回退 --imgsz。",
    )
    p.add_argument(
        "--front-gap",
        type=float,
        default=0.50,
        help="机头到目标躯干估计间距 0.50 至 1.13 米",
    )
    p.add_argument(
        "--seconds", type=float, default=None, help="预演默认30秒，实机默认持续至退出"
    )
    p.add_argument(
        "--strict-100x10",
        action="store_true",
        default=True,
        help="预演默认启用。同一三维点群每帧至少100点、连续10帧",
    )
    p.add_argument(
        "--max-forward",
        type=float,
        choices=FORWARD_PROFILES,
        default=None,
        help="远距前进速度上限，单位 m/s，实机自动跟随默认 0.90，其余默认 0.30",
    )
    p.add_argument(
        "--map-name", help="同一场地复用同名地图，支持中文、字母、数字、下划线和短横线"
    )
    p.add_argument(
        "--allow-sidestep", action="store_true", help="允许在已核实的侧方空地低速平移最多 8 cm"
    )
    p.add_argument(
        "--allow-reverse",
        action="store_true",
        help="允许短距退让，使用在线地面图还需 --rear-trail",
    )
    p.add_argument(
        "--search-step",
        action="store_true",
        help="丢失时允许沿已核实的侧前方路线绕障后转身搜索，初选时允许短距换位",
    )
    p.add_argument(
        "--rear-trail",
        action="store_true",
        help="仅封闭有人监护的空场，按增量环境地图选择每段 5 至 20 厘米的退距",
    )
    a = p.parse_args()
    if a.max_forward is None:
        a.max_forward = .90 if a.live and a.auto_follow else MAX_V
    if a.rear_trail and not a.allow_reverse:
        p.error("--rear-trail 需要 --allow-reverse")
    if a.search_step and not a.auto_search:
        p.error("--search-step 需要 --auto-search")
    if a.allow_reverse and a.live and not a.auto_follow:
        p.error("--allow-reverse 需要自动跟随")
    if a.allow_sidestep and a.live and not a.auto_follow:
        p.error("--allow-sidestep 需要自动跟随")

    if a.live and a.wall_samples:
        p.error("--wall-samples 仅支持预演")
    if a.live and a.save_images:
        p.error("保存图像仅支持预演")
    if a.auto_follow and not a.live:
        p.error("--auto-follow 需要 --live")
    if (a.auto_low or a.manual_low) and not a.auto_follow:
        p.error("切档选项需要 --live --auto-follow")
    if a.live and a.auto_search and not a.auto_follow:
        p.error("实机搜索需要 --auto-follow")
    a.auto_low = bool(a.live and a.auto_follow and not a.manual_low)
    if a.map_name is not None and not valid_place(a.map_name):
        p.error("场地名须为 1 到 64 个合法字符，不可用路径")
    a.seconds = a.seconds if a.seconds is not None else (0.0 if a.live else 30.0)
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
    if (
        not re.fullmatch("[A-Za-z0-9_.:-]{1,15}", a.interface)
        or not 0 <= a.domain <= 232
    ):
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
    if (
        getattr(a, "preview", None) is not (not a.live)
        or a.mode != ("follow" if a.live else "observe")
        or a.max_forward not in FORWARD_PROFILES
        or a.brake_test
        or (a.live and (not a.show or a.save_images))
    ):
        raise ValueError("R6.63 模式或参数不一致")
    print("R6.63 检查整条规划路线和当前指令。PLAN 为复核后的建议，SDK 显示运控请求。")
    folder = (
        ROOT / "runs" / ("AS2_R6_63_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    out = folder / "report"
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(
        model="AS2",
        version="R6.63",
        max_abs_vz_mps=MAX_ABS_VZ,
        max_xy_feedback_mps=MAX_SPEED_XY,
        max_forward_command_mps=a.brake_test or a.max_forward,
        corner_review63=a.corner_review,
        obstacle_method64="RANGE_HOUGH" if a.corner_review else "HOUGH",
        record_corners63=a.record_corners,
        near_speed_mps=NEAR_V_MPS,
        near_yaw_rad_s=NEAR_W_RAD_S,
        pivot_rad_s=PIVOT_W_RAD_S,
        moving_rad_s=DRIVE_W_RAD_S,
        brake_test=a.brake_test,
        forward_profiles=list(FORWARD_PROFILES),
        auto_follow=a.auto_follow,
        auto_search=a.auto_search,
        qwen_recover63=a.auto_search and not a.no_qwen_recover,
        recover_min_cos63=RECOVER_COS,
        search_step=a.search_step,
        allow_reverse=a.allow_reverse,
        allow_sidestep=a.allow_sidestep,
        rear_trail=a.rear_trail,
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
        imgsz=cfg["perception"]["imgsz"],
        interface=a.interface,
        domain=a.domain,
        network=host43.nic(a.interface),
        limits=LIMIT.parameters(),
        straight=dict(
            max_probe_m=horizon46(a.max_forward, a.distance, 6.),
            min_probe_m=0.40 if a.front_gap is not None else PROBE,
            max_front_from_center_m=round(FRONT - PROBE + horizon46(a.max_forward, a.distance, 6.), 3),
            half_width_m=SIDE,
        ),
    )
    tap = None
    print("输出目录", folder, flush=True)
    if a.corner_review:
        print("CR 墙角复核已接入跟随、绕障和搜索。试验算法可能漏判斜面或细障碍。", flush=True)
    if not a.brake_test:
        print(
            f"速度上限  远距直行 {a.max_forward:.2f} m/s  近距 {NEAR_V_MPS:.2f} m/s  近距转弯 {NEAR_W_RAD_S:.2f} rad/s  原地 {PIVOT_W_RAD_S:.2f} rad/s  行进转弯 {DRIVE_W_RAD_S:.2f} rad/s",
            flush=True,
        )
    print(
        f"正向障碍点离地 ≥ {POSITIVE_MIN * 100:.0f} cm，左右检查范围为中心线各 {SIDE * 100:.0f} cm。机身宽度模型 37.8 cm，最小通行包络宽 42 cm。",
        flush=True,
    )
    try:
        if (
            summary["network"].get("carrier") != 1
            or summary["network"].get("has_ipv4") is False
        ):
            raise RuntimeError("请核对 AS2 有线网卡与 IPv4 地址。")
        with (
            isolated() as matcher62,
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="flow66") as flow_pool,
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan21") as pool,
            (out / "trace.jsonl").open("x", buffering=1) as log,
            contextlib.closing(panel6.Panel(a, out)) as panel,
        ):
            tap = Tap(a, cfg, vision, target, panel, log, out)
            if getattr(a, "record_media", False):
                from media66 import Recorder
                tap.media = Recorder(folder, a.shot_every)
                print("本机媒体目录", tap.media.directory, flush=True)
            gmc = getattr(getattr(vision, "mot", None), "gmc", None)
            if getattr(gmc, "method", None) == "sparseOptFlow":
                tap.flow66 = vision.mot.gmc = FrameFlow(gmc, flow_pool)
            tap.pool = pool
            from maps57 import Catalogue

            site = Catalogue(ROOT / "maps", a.map_name, folder.name)
            site.matcher62 = matcher62
            tap.bg = Background(site)
            print(
                "场地地图",
                site.folder,
                site.status,
                "绿线为所选规划路线，蓝线为备选。橙色或灰蓝色为地图边界。",
                flush=True,
            )
            try:
                with tap.timing59.run():
                    summary["capture"] = host43.record(a, out, tap)
            finally:
                if tap.flow66 is not None:
                    tap.metrics["flow_invalid66"] = tap.flow66.invalid
                    vision.mot.gmc = gmc
                tap.close47()
            print(
                "地图结果",
                site.status,
                "依据本次地图补足地面检查的帧数",
                tap.metrics["map_support47"],
                "转向地图支持帧",
                tap.metrics["rear_nav57"],
                "本次在线地图支持退让帧",
                tap.metrics["rear58_SUPPORTED"],
                "通过规划复核的后退帧",
                tap.metrics["reverse_plans58"],
                "本帧后方直视覆盖帧",
                tap.metrics["rear_coverage57"],
                flush=True,
            )
    except BaseException as exc:
        summary["exception"] = type(exc).__name__
        raise
    finally:
        if tap:
            if tap.media is not None:
                summary["recording66"] = tap.media.close()
            summary.update(tap.summary())
        if summary.get("latency59"):
            print(
                "同帧发送前耗时 p50 / p95 ms",
                summary["latency59"]["to_send_ms59"],
                "相邻计划超过 240ms 预算次数",
                summary["latency59"]["over_budget"],
                "按点云间隔、配对和处理阶段分类",
                summary["latency59"]["over_by_source66"],
            )
        sport = summary["sport"] = host43.loadmeta(out / "sport_summary.json")
        if tap and a.live:
            stale = tap.latency59.stale_events(out/"drive_events.jsonl")
            summary["frame_stale66"] = stale
            if any(stale.values()):
                print("FRAME_STALE 停车与撤销分别统计", stale, flush=True)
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
            *[
                summary.get(k, 0)
                for k in ("depth37_accepted", "depth37_unresolved", "depth37_nearer")
            ],
        )
        print(
            "关节覆盖帧 / 几何匹配点 / 左前格匹配点 / 启用过滤后的腿部点"
            if getattr(a, "leg_filter", False)
            else "关节记录模式 LOG_ONLY，以下几何计数未计算",
            *[
                summary.get(k, 0)
                for k in (
                    "joint29_OK",
                    "leg_matches29",
                    "leg_left_cell29",
                    "leg_removed29",
                )
            ],
        )
        if a.live and a.auto_follow:
            print(
                "自动启动次数",
                sport.get("sessions"),
                "实际停车原因",
                sport.get("stop_reasons"),
            )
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
                print(
                    "后退计划帧 / SDK 成功应答次数 / 各段里程计后退净位移(m)，空值表示证据不足",
                    summary.get("nav50_BACKUP57", 0),
                    data["acknowledged_moves"].get("reverse", 0),
                    [seg["net_back_m"] for seg in data["rear_intervals62"]],
                )
                print(
                    "雷达提前处理配对帧 / 显示过期次数 / 上一帧采集至本帧发送超过240ms的次数",
                    summary.get("raw_prefetched62", 0),
                    summary.get("display_expired62", 0),
                    summary.get("late_matching62", 0)
                    + summary.get("late_no_match62", 0),
                )
                summary["braking30"] = from_dir(out)
                print(
                    "制动统计（机身里程计估计）", summary["braking30"]["max_forward_m"]
                )
                if a.brake_test:
                    print(
                        "完整制动标定段数",
                        summary["braking30"]["completed_brake_samples"],
                    )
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
        try:
            from maps57 import inventory

            count60 = inventory(ROOT / "maps")
            summary["inventory60"] = count60
            print(
                "本机当前底图",
                count60["total"],
                "去重后可匹配",
                count60["unique"],
                "历史或临时快照",
                count60["versions"],
            )
        except Exception as exc:
            summary["inventory_error60"] = type(exc).__name__
        bundle(folder, summary, tap.snapshots.files if tap else ())
        if tap and tap.total:
            try:
                from layers60 import finish60

                finish60(folder)
            except Exception as exc:
                print(
                    "地图网页生成失败，可通过 --replay 重建",
                    type(exc).__name__,
                    str(exc)[:200],
                )
        if tap and tap.media is not None and tap.media.video_count:
            from media66 import export
            print("采集会话已结束，正在本机导出视频和动图。", flush=True)
            try:
                export(folder, a.shot_every, recorded=not tap.media.error)
            except Exception as exc:
                print("媒体导出失败，可用 --export-media 重试", str(exc)[:200], flush=True)
    return (
        0
        if summary.get("processed") and summary["capture"].get("finished") and not error
        else 1
    )


def main():
    os.chdir(ROOT)
    cv2.setNumThreads(2)
    a = parse()
    if a.audit_report:
        from audit22 import review

        print(
            __import__("json").dumps(
                review(a.audit_report), ensure_ascii=False, indent=2
            )
        )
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
    if a.max_forward > MAX_V:
        print(f"已选远距前进上限 {a.max_forward:.2f} m/s。制动参数尚未实机标定，请在封闭空地监护验证。")
    if a.search_step:
        if a.allow_reverse and a.rear_trail:
            print("丢失目标且前方近处受阻时，优先核实退路并分段直退，再转身搜索。")
        print("目标丢失时可能向空侧转向并低速绕行最多 1.60 米，再转身搜索。S 取消。")
    if a.allow_sidestep:
        print("已启用短距侧移。请保持机身两侧及盲区无人、无新障碍，随时接管。")
    if a.rear_trail:
        print(
            f"已允许按增量环境地图自动直退，每段目标 {REVERSE_DISTANCE * 100:.0f} 厘米，"
            f"含制动余量优先核实 {REVERSE_PROBE * 100:.0f} 厘米，速度上限 {REVERSE_SPEED:.2f} m/s。"
            "后方盲区无法发现新进入的人或物，仅限封闭空地，专人看护后方，随时接管。"
        )
    if a.auto_search:
        print(
            "已开启分段搜索。新任务未选中或丢失时可自动原地转一圈，重新观察可能再次请求 Qwen。S 取消，Q 退出。"
        )
        if not a.no_qwen_recover:
            print("丢失后本地找回未确认时，后台向 Qwen 发送原描述、目标及候选人的分割截图。"
                  "可用 --no-qwen-recover 关闭丢失复核。", flush=True)
    if a.front_gap is not None:
        print(
            f"机头至目标躯干估计间距 {a.front_gap:.2f} m，机身中心前向目标 {a.distance:.2f} m。无法保证脚部净距。"
        )
    print(
        (
            "实机自动跟随，可能自动切低速档并起步。"
            if a.auto_follow
            else "实机手动启动，窗口 F 确认。"
        )
        if a.live
        else "只读预演，无运动下发。",
        flush=True,
    )
    print(
        "开始前保持静止约 2 秒。Qwen 选人时会发送带编号的图像和描述。窗口 S 或空格停止，Q 退出，R 重选。",
        flush=True,
    )
    if a.save_images:
        print("报告将包含未打码的现场对照图，分享前请检查。", flush=True)
    if a.record_media:
        print(f"已开启本机第一视角录像，每 {a.shot_every:g} 秒截图。视频和截图可能包含人脸，不进入报告 ZIP。", flush=True)
    nic = host43.nic(a.interface)
    if nic.get("carrier") != 1 or nic.get("has_ipv4") is False:
        print(
            f"网卡 {a.interface} 尚未接通或缺 IPv4。先运行 ip -4 addr show {a.interface} 核对之前的有线网络配置。"
        )
        return 2
    vision = vision_for(cfg, a.device, a.imgsz)
    local43.configure(True)
    return session(a, cfg, vision, Target(cfg, a.command, preview=False,
                                         qwen_recover=not a.no_qwen_recover))


if __name__ == "__main__":
    raise SystemExit(main())
