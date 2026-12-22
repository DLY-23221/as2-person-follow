"""Operator feedback only. These functions do not send commands or grant permission."""

from collections import Counter
import json
from limits6 import FRAME_MAX


def cue(r, s):
    state = r.get("state")
    why = s.get("why", "NO_FEEDBACK")
    plan = r["follow6"]["why"]
    active = s.get("active", False)
    if s.get("fault35"):
        return (
            "FAULT / Q SAVE",
            f"故障 {s['fault35']}，请用遥控器确认停稳，Q 保存退出。R 无法清除故障",
        )
    if why == "STOP_ACK_WAIT":
        return ("STOP / RETRY", "尚未收到停车确认，正在重试停车。请用遥控器确认停稳，S 取消任务。")
    if plan == "SELF_REF_UNCERTAIN" or r.get("path", {}).get("status") == "SELF_REF_UNCERTAIN":
        path = r.get("path", {})
        n, ratio = path.get("anchor_n"), path.get("anchor_match")
        detail = f"参考点 {n} 个，匹配率 {ratio:.2%}。" if ratio is not None else ""
        return ("AUTO / SELF CHECK", detail + "机身回波复核中，地图暂停更新，等待有效新观测。")
    if s.get("waiting35") and s.get("auto_task"):
        if why == "CHECKING_STOP":
            return ("AUTO / STOP CHECK", "正在确认停稳。任务已保留，S 取消")
        if why == "WAIT_FRESH" and plan == "SCAN57":
            return ("AUTO / RECHECK", "正在复核新数据和搜索路径，通过后自动继续。S 取消")
    if why == "FRAME_STALE":
        return (
            "FRAME LATE",
            "运控未及时收到有效新帧，已暂停。新帧和原任务重新通过检查后才能恢复。",
        )
    if plan == "PROCESS_STALE":
        return ("COMPUTE LATE", "当前帧计算超过有效期。任务保留，等待新计划。")
    if why == "STATE_STALE":
        return ("FEEDBACK LATE", "运动状态反馈超时，等待新反馈。")
    if why == "NO_REVERSE_FEEDBACK":
        return ("BACKUP / CHECK MOTION", "退距不足或方向异常，本任务已暂停倒车。请核实实机方向和里程计。")
    brake = r.get("nav50", {}).get("brake63")
    if brake and plan == "PATH_BLOCKED":
        label = {"FORWARD": "前移", "SIDE": "侧移", "YAW": "偏航"}[brake["cause"]]
        return ("BACKUP / " + brake["cause"], f"预测{label}超限，暂停直退，保留本段终点。")
    if plan == "UNKNOWN_GROUND":
        return ("GROUND COVERAGE", "拟执行路线上的地面证据不足，等待重新规划。")
    if plan == "CENTER57":
        return ("CENTER / YAW ONLY", "目标在画面侧边，正在原地转向。测距恢复后再前进。")
    if plan == "WIDE_DEPTH":
        return ("DEPTH REVIEW", "已识别目标，躯干雷达点距离分散，暂停移动并重新测距。")
    phase = (r.get("seek57") or {}).get("phase", "")
    if phase.startswith("SWEEP_") and state == "LOST":
        denial = r["seek57"].get("retreat_denied63")
        info = "退路检查未通过 " + denial if denial else "暂无可执行退路"
        return ("SEARCH / " + (denial or phase), "目标已丢失，转身受阻。" + info + "，正在重新检查。")
    if phase.startswith("BYPASS"):
        return (phase, "丢失目标，正在检查绕行路线和转身空间。S 取消。")
    if plan == "SCAN57":
        covered = r.get("seek57", {}).get("covered", 0.)
        return (f"SCAN {covered:.0f}/360", "转身寻找目标，确认身份后恢复跟随。S 取消。")
    if plan == "SIDESTEP57" and r["follow6"].get("valid"):
        side = "LEFT" if r["follow6"]["cmd"][1] > 0 else "RIGHT"
        return ("SIDE / " + side, "计划短距侧移，观察机身两侧。按 S 取消。")
    if plan == "IDENTITY_REVIEW":
        return ("CHECK ID", "目标身份暂未确认，已暂停，等待同一目标恢复。")
    turn = r.get("nav50", {}).get("turn61") or {}
    if (
        turn.get("reason") == "PIVOT"
        and plan == "NAV_PIVOT"
        and r["follow6"].get("valid")
    ):
        side = "LEFT" if turn["delta_rad"] > 0 else "RIGHT"
        return (
            "PIVOT / " + side,
            "原地调整方向，逐帧检查机头、机尾和两侧。",
        )
    a = r.get("nav50", {}).get("attempt60") or {}
    if a.get("phase") == "SWEEP_VETO" and r.get("nav50", {}).get("edge62", {}).get(
        "exit"
    ):
        return ("EXIT / OCCUPIED", "退路或当前机身包络与占用冲突，正在重算。")
    if a.get("phase") == "SWEEP_VETO":
        return ("RETREAT / BLOCKED", "直退包络与占用冲突或尾部缺少地面证据，保持静止。")
    if a.get("phase") == "REAR_VETO":
        reason = (r.get("rear58") or {}).get("reason", "UNKNOWN")
        return ("REAR / " + reason, "当前退路未通过复核，保持静止。请检查机尾盲区。")
    if a.get("phase") == "READY":
        return ("RETREAT / READY", "已规划短退，等待运控复核，尚未确认执行。")
    if a.get("phase") == "NEED_NEW_APPROACH":
        return ("RETREAT / REPLAN", "本次短退段已结束或已过期，正在检查新路线。")
    if r.get("nav50", {}).get("planner_mode56") == "REPLAN_AFTER_BACKUP":
        return ("BACKUP / REPLAN", "退让结束，停车复核后重新规划。S 取消")
    if plan == "BACKUP57" and r["follow6"].get("valid"):
        return (
            "BACKUP / " + r.get("rear58", {}).get("source", "CHECK"),
            "计划低速后退，注意机尾盲区。按 S 取消",
        )
    if r.get("nav50", {}).get("planner_mode56") == "START_OVERLAP":
        return (
            "START OVERLAP / S STOP",
            "机身轮廓与地图重叠，复核离开方向。已贴住时请先停止并接管。",
        )
    if r["follow6"].get("action57") and r["follow6"].get("valid"):
        return (
            plan + " / S STOP",
            "当前候选动作 " + plan + "，以 SDK 反馈为准。按 S 停止",
        )
    if (
        plan == "TRAJECTORY_BLOCKED"
        and r.get("sweep17", {}).get("recovery48") == "FOOTPRINT"
    ):
        return (
            "BODY ZONE / S STOP",
            "当前检查框已与障碍格重叠。每帧复查，清空后可能自动恢复。若已贴住请按 S 取消并接管。",
        )
    if plan in ("PATH_BLOCKED", "TRAJECTORY_BLOCKED"):
        return ("PATH / REPLAN", "路径检查未通过，任务保留，等待可行路线。")
    if s.get("waiting35") and s.get("auto_task"):
        if s.get("wait_reason45") == "TARGET_CHANGED" and why == "WAIT_FRESH":
            return (
                "AUTO / CHECK ID",
                "目标编号发生变化，等待原目标或重识别确认。S 取消",
            )
        if state in ("LOST", "CONFIRM", "UNCERTAIN"):
            return (
                "AUTO / FIND TARGET",
                "等待找回原目标，复核通过后会自行起步。S 取消",
            )
        return (
            "AUTO / RECHECK",
            "任务保留，正在复核通信、原目标和路径，通过后会自行起步。S 取消",
        )
    if s.get("auto_task") and why in (
        "FRAME_STALE",
        "WAIT_FRESH",
        "STATE_STALE",
        "PROCESS_STALE",
    ):
        return (
            "AUTO / WAIT DATA",
            "暂停运动，保留任务。新数据和原目标复核通过后自动继续。S 取消",
        )
    if why in ("NO_FEEDBACK", "FRAME_STALE", "STATE_STALE", "ACK_WAIT"):
        return ("WAIT FOR DATA", "等待新画面和运控反馈，先确认机器狗停稳")
    if active and plan == "REID_RECHECK":
        return ("AUTO  /  CHECK ID", "已停车，正在重新核对原目标，无需按 F。S 撤销")
    if why == "CHECKING_STOP" and active:
        reason = s.get("settling_for64")
        if reason:
            return ("WAIT STILL / " + reason, f"因 {reason} 停车，正在确认停稳。任务保留，S 撤销。")
        return (
            "AUTO  /  WAIT STILL",
            "已暂停，保留跟随授权。停稳并复核通过后可自行继续，S 撤销",
        )
    if why == "CHECKING_STOP":
        return ("CHECKING STOP", "正在检查是否已停稳")
    if why == "BRAKE_DONE":
        return (
            "TRIAL DONE / Q SAVE",
            "制动试验已停稳，Q 保存报告。是否形成完整样本以报告为准。",
        )
    if why == "BRAKE_INTERRUPTED":
        return (
            "INTERRUPTED / Q SAVE",
            f"本轮已中断并停稳，原因 {s.get('trial_outcome')}。Q 保存报告。",
        )
    if s.get("brake_test") and s.get("auto_task") is None and not active:
        return (
            "TRIAL OFF / Q SAVE",
            "本轮制动试验结束，确认停稳后 Q 保存。R 会重新选人并启动下一轮。",
        )
    if s.get("auto_enabled") and s.get("auto_task") is None and not active:
        cause = s.get("auto_off_reason45") or "RESELECT"
        return (
            "AUTO OFF / " + cause,
            f"自动跟随已撤销，原因 {cause}。确认现场后，按 R 或输入新描述启动新任务",
        )
    if plan == "BRAKE_ALIGN":
        return (
            "BRAKE / CENTER",
            "单次制动测试，目标请在机身正前方 2.5 米以外。居中且检查通过将自动起步。",
        )
    if why == "STARTING":
        return ("START CHECK", "启动复核中，无需再次按 F")
    if not active and why == "NEED_LOW" and s.get("auto_low44") and s.get("auto_task"):
        return ("AUTO / LOW", "等待停稳和首个有效目标计划，自动切低速档并复核。S 取消")
    if not active and why == "NEED_LOW":
        return (
            ("L   SET LOW", "保持静止，在画面按 L 切低速档")
            if s.get("can_low")
            else ("WAIT FOR LOW", "等待机身站稳和低速档检查")
        )
    if why in ("LOW_RPC_ERROR", "LOW_NOT_VERIFIED"):
        return (
            "LOW / FAILED",
            "低速档请求失败或未读回确认，保持停止。请核对遥控器档位，按 Q 保存报告。",
        )
    if why == "VERIFY_LOW":
        return ("CHECKING LOW", "正在确认低速档")
    if state == "RETRY_WAIT":
        return ("QWEN / RETRY", "选人请求暂时失败，将使用新画面自动重试，无需按 R")
    if state in ("RESELECT", "PAUSED", "AMBIGUOUS", "API_ERROR", "NO_MATCH"):
        return ("R   RESELECT", "按 R 重选或在终端输入新描述")
    if s.get("auto_task") and r.get("seek43"):
        phase = r["seek43"]["phase"]
        if plan in ("SEARCH_LEFT", "SEARCH_RIGHT"):
            side = "左" if plan == "SEARCH_LEFT" else "右"
            return (
                "SCAN / " + plan[7:],
                f"计划向{side}原地搜索。找到候选后先停转复核。S 取消",
            )
        if plan in ("UNKNOWN_GROUND", "TRAJECTORY_BLOCKED"):
            return ("SCAN / " + plan, "转向路径未通过检查，保持静止并继续识别。S 取消")
        if phase == "WAIT_CLEAR":
            return (
                "NEAR / WAIT",
                "已记住目标方向，上次有效距离过近，等待原目标重新出现。S 取消",
            )
        if phase == "WAIT_RETURN":
            return ("WAIT RETURN", "本轮搜索结束，等待原目标重新出现。S 取消")
        if phase == "REVIEW":
            return ("CHECK ID", "有待复核的候选，停止转向，继续核对原目标。S 取消")
    if s.get("auto_task") and not active and state in ("LOST", "CONFIRM", "UNCERTAIN"):
        return (
            "AUTO / FIND TARGET",
            "等待重新确认原目标，找回且路径通过后可自行继续。S 取消",
        )
    if state in ("LOST", "CONFIRM", "UNCERTAIN") and not active:
        return (
            "LOOKING FOR TARGET",
            "正在找回原目标，重新锁定后按画面提示操作。R 可重选",
        )
    if state == "ASKING":
        return ("SELECTING", "正在按描述选人")
    if active:
        if s.get("recovering"):
            return ("PAUSED  /  RECHECK", "暂停复核，条件恢复后可能继续，按 S 取消")
        if why == "ALIGN_REVIEW":
            return ("ALIGN / RECHECK", "正在复核距离，仅原地对准。S 取消")
        if why == "AT_DISTANCE":
            return ("HOLDING DISTANCE", "已到跟随距离，目标走远后可继续跟随")
        if why in (
            "NAV_DRIVE",
            "NAV_PIVOT",
            "APPROACH",
            "APPROACH_TURN",
            "DETOUR",
            "ALIGN_ONLY",
            "ALIGN_DEPTH",
            "ALIGN_BLOCKED",
        ):
            return ("FOLLOW ON   /   S STOP", "跟随中，按 S 或空格撤销")
        return ("PAUSED  /  S CANCEL", "跟随暂停，条件恢复后可能继续，按 S 取消")
    if s.get("auto_task") and why in ("READY", "STABILIZING", "NOT_STILL"):
        return ("AUTO / START CHECK", "自动启动复核中，无需按 F。S 撤销")
    if (
        s.get("can_start") is True
        and why in ("READY", "STABILIZING")
        and r.get("target_id")
        and r["follow6"].get("valid")
    ):
        return ("F   START FOLLOW", "核对绿框内的人和路径，确认后在画面按 F")
    if plan == "TRAJECTORY_BLOCKED" and why == plan:
        return ("PATH BLOCKED", "当前轨迹有阻挡，复核通过后才能启动")
    return ("WAIT  /  " + why, "尚未启动，当前状态 " + why)


def review(out):
    def rows(name):
        path = out / name
        if path.is_file():
            with path.open() as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(r, dict):
                        yield r

    import statistics

    start = None
    durations, settle = [], []
    by_seq = {}
    events = Counter()
    causes = Counter()
    success = Counter()
    for r in rows("drive_events.jsonl"):
        tag = r.get("event")
        if tag:
            events[tag] += 1
        if tag in ("STOP", "DISARM", "REJECT", "FAULT"):
            causes[tag + "_" + str(r.get("why"))] += 1
        if tag == "QUIET" and "delay" in r:
            settle.append(r["delay"])
        if tag == "STOP" and r.get("acknowledged"):
            if start is not None and r.get("t") is not None:
                durations.append(r["t"] - start)
            start = None
            if r.get("why") == "TRAJECTORY_BLOCKED" and "seq" in r:
                by_seq[r["seq"]] = True
        if tag == "MOVE" and r.get("code") == 0:
            if start is None:
                start = r.get("t")
            x, _, w = r["cmd"]
            success[
                "forward"
                if x > 0
                else "reverse"
                if x < 0
                else "turn_only"
                if w
                else "zero"
            ] += 1
            if x > 0 and w:
                success["forward_turn"] += 1
    prev = None
    gaps = []
    camera = Counter()
    for r in rows("camera.jsonl"):
        camera[r["state"]] += 1
        if r["state"] != "NEW":
            continue
        if prev is not None and r["t"] - prev > FRAME_MAX:
            gaps.append(round((r["t"] - prev) * 1000, 1))
        prev = r["t"]
    stop_causes, stop_cells = Counter(), Counter()
    if by_seq:
        for r in rows("trace.jsonl"):
            if r.get("seq") not in by_seq:
                continue
            w = r.get("sweep17", {})
            stop_causes[w.get("source19", "UNKNOWN")] += 1
            for i, j in w.get("hits", []):
                stop_cells[f"{i * 5},{j * 5}"] += 1

    def stats(values):
        return (
            {
                "n": len(values),
                "total_s": round(sum(values), 3),
                "median_s": round(statistics.median(values), 3),
                "max_s": round(max(values), 3),
            }
            if values
            else {"n": 0}
        )

    from audit62 import feedback_intervals

    reverse = feedback_intervals(rows("drive_events.jsonl"), rows("sport_state.jsonl"))
    return dict(
        rear_intervals62=reverse,
        completed_move_intervals=stats(durations),
        quiet_delays=stats(settle),
        actual_stop_sources=dict(stop_causes),
        hit_cells_cm=dict(stop_cells),
        events=dict(events),
        causes=dict(causes),
        acknowledged_moves=dict(success),
        camera=dict(camera),
        camera_gaps_over_240ms=len(gaps),
        max_long_gap_ms=max(gaps, default=None),
        pairing="lidar_trigger",
        time_shift_ms=None,
    )
