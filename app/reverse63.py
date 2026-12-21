"""Single, operator-triggered AS2 reverse direction check. No navigation session."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import sys
import tempfile
import termios
import time
import tty
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sport56 import Native, TOPICS, make_backend, inspect_service, save
from limits6 import FB_MAX, check_state, quiet
from tune63 import MOVE_INTERVAL_S


PROFILES = {
    "A": (-.05, .6), "B": (-.05, 1.2),
    "C": (-.08, .6), "D": (-.08, 1.2),
    "E": (-.10, .6), "F": (-.12, .6),
}
OBSERVATIONS = {b"0": "UNCLEAR", b"1": "BACK", b"2": "IN_PLACE", b"3": "FORWARD"}
SPEED_MIN, SPEED_MAX = -.6, -.01
DURATION_MIN, DURATION_MAX = .1, 10.
BASE_SPEED_LIMIT = .18
SPEED_HELP = f"倒车速度，{SPEED_MIN} 到 {SPEED_MAX} m/s"
DURATION_HELP = f"发令时间上限，{DURATION_MIN} 到 {DURATION_MAX:g} 秒"


def resolve(profile=None, speed=None, duration=None):
    if speed is None and duration is None:
        name = "B" if profile is None else profile
        if name not in PROFILES:
            raise ValueError("UNKNOWN_PROFILE")
        return name, *PROFILES[name]
    if profile is not None or speed is None or duration is None:
        raise ValueError("--speed 和 --duration 必须一起指定，不能与 --profile 混用")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (speed, duration)):
        raise ValueError("速度和时间必须为有限数值")
    if not SPEED_MIN <= speed <= SPEED_MAX:
        raise ValueError("--speed 超出范围。" + SPEED_HELP)
    if not DURATION_MIN <= duration <= DURATION_MAX:
        raise ValueError("--duration 超出范围。" + DURATION_HELP)
    return "CUSTOM", float(speed), float(duration)


def displacement(origin, sample):
    c, s = math.cos(origin["heading"]), math.sin(origin["heading"])
    dx, dy = [a-b for a,b in zip(sample["position"][:2], origin["position"][:2])]
    return -100*(c*dx+s*dy), 100*(c*dy-s*dx)


def sustained_cm(r):
    """Seconds to the first sample of a sustained 1 cm odometric retreat.

    Post-run diagnostic only. Exclude coasting after StopMove and isolated
    estimates. The final run must span at least 100 ms of fresh feedback.
    """
    if not r.get("moves") or not r.get("samples") or not r.get("origin"):
        return None
    start = r["moves"][0]["t"]
    first = previous = None
    for sample in r["samples"]:
        t = sample["t"]
        if t < start or displacement(r["origin"], sample)[0] < 1.:
            first = previous = None
            continue
        if previous is None or not 0 < t-previous <= FB_MAX:
            first = t
        previous = t
    if first is None or previous-first < .1-1e-8:
        return None
    return round(first-start, 3)


def assessment(r):
    """Operator observation and feedback must agree. No authorization to move."""
    if r.get("error") or not r.get("stopped"):
        return "未完成"
    if r.get("reason") not in ("TIME_LIMIT", "DISTANCE") or r.get("observed") == "FORWARD":
        return "异常，暂停试验"
    if r.get("back_cm", 0) <= -1.5:
        return "停稳后里程计前移，暂停试验" + ("（看不清）" if r.get("observed") == "UNCLEAR" else "")
    if r.get("observed") == "UNCLEAR":
        return "看不清，方向未确认"
    if r.get("observed") == "IN_PLACE":
        return "现场踏步"
    if r.get("observed") != "BACK":
        return "缺少现场确认"
    if min(r.get("at_stop_cm", 0), r.get("back_cm", 0)) < 1.:
        return "退距不足或反馈冲突"
    if sustained_cm(r) is None:
        return "未持续达到 1 cm，方向未确认"
    return "方向一致"


def compare(folder):
    # A later clarification can withdraw an observation, never certify a run.
    review = folder / "reverse_unclear.json"
    unclear = json.loads(review.read_text()) if review.exists() else []
    if not isinstance(unclear, list) or not all(isinstance(k, str) for k in unclear):
        raise ValueError("无法核对现场更正记录")
    print("组别   指令(m/s)   上限(s)  实发(s)  达1cm(s)  停车时(cm)  停稳后(cm)   原因 / 现场对照")
    confirmed = []
    for path in sorted(folder.glob("AS2_reverse_*.json")):
        try:
            r = json.loads(path.read_text())
        except (OSError, ValueError):
            print("无法读取", path)
            continue
        if not isinstance(r, dict) or not r.get("moves"):
            continue
        name = r.get("profile")
        if name is None and path.name == "AS2_reverse_20261221_174025.json":
            name = "B"
            if r.get("origin") and r.get("samples"):
                r["at_stop_cm"] = displacement(r["origin"], r["samples"][-1])[0]
        if name == "CUSTOM":
            try:
                _, vx, limit = resolve(speed=r["command_mps"], duration=r["time_limit_s"])
            except (KeyError, ValueError):
                print("自定义参数记录异常", path)
                continue
        elif name in PROFILES:
            vx, limit = PROFILES[name]
            vx, limit = r.get("command_mps", vx), r.get("time_limit_s", limit)
        else:
            continue
        if path.name in unclear and r.get("observed") == "BACK":
            r["observed"] = "UNCLEAR"
        onset = sustained_cm(r)
        reached = "--" if onset is None else f"{onset:.3f}"
        result = assessment(r)
        if result == "方向一致":
            confirmed.append((abs(vx), name))
        def show(metric):
            return f"{r[metric]:+.2f}" if metric in r else "--"
        reason = r.get("reason", "ABORT")
        if r.get("stop_detail"):
            reason += f"（{r['stop_detail']}）"
        print(f"{name:<6} {vx!s:>8} {limit!s:>8} {r.get('elapsed_s',0):>8.3f}"
              f" {reached:>8} {show('at_stop_cm'):>10} {show('back_cm'):>11}   "
              f"{reason} / {result}  {path.stem[12:]}")
    print("退距正数为后退。达1cm 仅统计发令期间持续至少 0.10 秒并保持到停车请求前末帧的里程计退距。")
    if confirmed:
        speed, name = min(confirmed)
        print(f"已有方向一致记录的最低指令幅值为 {speed} m/s（{name} 组），仅供对照。")
    else:
        print("尚无现场观察与里程计均确认后退的组别。")


def stationary(rx, cancel, clock, sleep, duration=.5, timeout=3., samples=None):
    start = clock()
    still = last = None
    while clock() - start < timeout:
        if cancel():
            raise RuntimeError("CANCELLED")
        f = rx.read()
        if f:
            if samples is not None:
                samples.append(f)
            now = clock()
            if check_state(f, now) != "OK" or not quiet(f) or (last and now-last > FB_MAX):
                still = None
            else:
                if still is None:
                    still = now
                if now - still >= duration:
                    return f
            last = now
        sleep(.005)
    raise RuntimeError("NO_STATIONARY_FEEDBACK")


def check_gear(client):
    state = inspect_service(client)
    if not state["ready"]:
        raise RuntimeError(",".join(state["blocked_by"]) + "，请确认机器狗处于正常行走模式和低速档")


def prepare(client, rx, cancel, wait_key, clock=time.monotonic, sleep=time.sleep):
    stationary(rx, cancel, clock, sleep, timeout=6.)
    if inspect_service(client)["blocked_by"] == ["NEED_LOW"]:
        wait_key(b"l", "当前为普通档。单按 L 切到低速档，不起步。")
        stationary(rx, cancel, clock, sleep)
        if inspect_service(client)["blocked_by"] != ["NEED_LOW"] or cancel():
            raise RuntimeError("LOW_RECHECK_FAILED")
        code = client.SpeedLevel(0)
        if type(code) is not int or code != 0:
            raise RuntimeError("LOW_RPC_ERROR")
        deadline = clock() + 1.5
        while clock() < deadline and inspect_service(client)["blocked_by"] == ["NEED_LOW"]:
            if cancel():
                raise RuntimeError("CANCELLED")
            sleep(.1)
        stationary(rx, cancel, clock, sleep)
    check_gear(client)
    wait_key(b"b", "准备完成。确认场地清空后单按 B 开始。运动中按空格请求停车。")


def trial(client, rx, report, cancel, clock=time.monotonic, sleep=time.sleep, *,
          profile=None, speed=None, duration=None):
    profile, vx, duration = resolve(profile, speed, duration)
    report.update(profile=profile, command_mps=vx, time_limit_s=duration, distance_cm=5.)
    check_gear(client)
    origin = stationary(rx, cancel, clock, sleep, duration=.15, timeout=.45)
    report.update(origin=origin, samples=[], moves=[], stopped=False)
    start = last = clock()
    sent = None
    f = origin
    back = side = 0.
    speed_limit = BASE_SPEED_LIMIT
    try:
        while True:
            if cancel():
                raise RuntimeError("CANCELLED")
            reading = rx.read()
            now = clock()
            if now-last > FB_MAX:
                raise RuntimeError("STATE_GAP")
            if reading:
                f = reading
                last = now
                report["samples"].append(f)
            status = check_state(f, now)
            if status != "OK":
                raise RuntimeError(status)
            if reading:
                previous = back, side
                back, side = displacement(origin, f)
                speed_limit = feedback_limit(vx, previous, back, side)
            yaw = math.remainder(f["heading"]-origin["heading"], math.tau)
            detail = deviation(side, yaw, f["speed"], speed_limit)
            if detail:
                report.update(reason="DEVIATION", stop_detail=detail)
                break
            if back <= -1.5:
                report["reason"] = "WRONG_DIRECTION"
                break
            if back >= 5. or now-start >= duration:
                report["reason"] = "DISTANCE" if back >= 5. else "TIME_LIMIT"
                break
            if sent is None or now-sent >= MOVE_INTERVAL_S:
                if sent is not None and now-sent > FB_MAX:
                    raise RuntimeError("COMMAND_GAP")
                sent = now
                record = dict(t=sent, vx=vx)
                report["moves"].append(record)
                code = client.Move(vx, 0., 0.)
                record.update(code=code, rpc_ms=1000*(clock()-sent))
                if type(code) is not int or code != 0 or record["rpc_ms"] > 80:
                    raise RuntimeError("MOVE_RPC_FAILURE")
            sleep(.005)
    finally:
        if sent is not None:
            report["elapsed_s"] = clock()-start
            for attempt in range(1, 4):
                report["stop_attempts"] = attempt
                try:
                    code = client.StopMove()
                except Exception:
                    continue
                if type(code) is int and code == 0:
                    break
            else:
                raise RuntimeError("STOP_UNCONFIRMED，立即用遥控器接管！")
            report["settling"] = []
            try:
                end = stationary(rx, lambda: False, clock, sleep, duration=.35, timeout=2.,
                                 samples=report["settling"])
            except Exception as exc:
                raise RuntimeError("未确认停稳，立即用遥控器接管！") from exc
            back, side = displacement(origin, end)
            report.update(stopped=True, end=end, back_cm=round(back, 3), side_cm=round(side, 3))
            if report["samples"]:
                before = report["samples"][-1]
                report.update(at_stop_cm=round(displacement(origin, before)[0], 3),
                              sample_age_ms=round(1000*(start+report["elapsed_s"]-before["t"]), 2))


def feedback_limit(vx, previous, back, side):
    # Use consecutive positions in the starting body frame. A speed norm
    # alone cannot distinguish reversing from forward or sideways motion.
    step_back, step_side = back - previous[0], side - previous[1]
    if back > 0 and step_back > abs(step_side):
        return max(BASE_SPEED_LIMIT, abs(vx))
    return BASE_SPEED_LIMIT


def deviation(side, yaw, speed, speed_limit):
    return "，".join(f"{label} {value:.4f} > {limit} {unit}"
                     for label, value, limit, unit in (
                         ("侧移幅度", abs(side), 3, "cm"),
                         ("偏航幅度", abs(yaw), .08, "rad"),
                         ("反馈平面速度", speed, speed_limit, "m/s"))
                     if value > limit)


def parse_request(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--summary", action="store_true", help="只读汇总已有实验")
    mode.add_argument("--live", action="store_true", help="等待现场按键后仅执行一次")
    parser.add_argument("--profile", choices=tuple(PROFILES), type=str.upper, action="append")
    parser.add_argument("--speed", type=float, action="append", help=SPEED_HELP)
    parser.add_argument("--duration", type=float, action="append", help=DURATION_HELP)
    args = parser.parse_args(argv)
    fields = ("profile", "speed", "duration")
    if any(len(getattr(args, field) or []) > 1 for field in fields):
        parser.error("每个参数只能指定一次")
    request = {field: getattr(args, field)[0] for field in fields if getattr(args, field)}
    if args.summary:
        if request:
            parser.error("汇总模式不能指定实机参数")
        return None
    try:
        resolve(**request)
    except ValueError as exc:
        parser.error(str(exc))
    return request


def main():
    root = HERE.parent
    request = parse_request()
    if request is None:
        return compare(root / "runs")
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise SystemExit("须在本机交互终端使用")
    profile, vx, duration = resolve(**request)
    iface = "enp129s0"
    socket.if_nametoindex(iface)
    if Path("/sys/class/net", iface, "carrier").read_text().strip() != "1":
        raise SystemExit("请先接通 AS2 有线网卡 " + iface)
    sys.path.insert(0, str(root / "sdk"))
    import camera_worker
    output = root / "runs" / time.strftime(f"AS2_reverse_%Y%m%d_%H%M%S_{profile}.json")
    output.parent.mkdir(exist_ok=True)
    report = dict(interface=iface, profile=profile, command_mps=vx, time_limit_s=duration)
    shutdown = []
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM, signal.SIGTSTP):
        signal.signal(sig, lambda *args: shutdown.append(True))
    fd = sys.stdin.fileno()

    def cancelled():
        return bool(shutdown or select.select([fd], [], [], 0)[0])

    def wait_key(expected, prompt):
        if cancelled():
            raise RuntimeError("CANCELLED")
        print(prompt + " 15 秒内按键，无需回车。其他键取消。")
        deadline = time.monotonic() + 15.
        while not cancelled() and time.monotonic() < deadline:
            time.sleep(.01)
        if shutdown or time.monotonic() >= deadline or os.read(fd, 1).lower() != expected:
            raise RuntimeError("CANCELLED")

    print("单次方向测试，无避障。仅限封闭平坦空地，前后留空，专人从侧面监护后方，遥控器随时接管。")
    print(f"{profile} 组，低速档 {vx} m/s。退 5 cm 或发令 {duration} 秒即请求停车，停稳距离可能更长。")
    if abs(vx) > BASE_SPEED_LIMIT:
        print(f"里程计确认沿后方移动时，反馈平面速度上限为 {abs(vx)} m/s，"
              f"其余情况为 {BASE_SPEED_LIMIT} m/s。")
    with (output.parent / ".reverse63.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        init, _ = camera_worker.load_sdk(Path(tmp))
        from unitree_sdk2py.core import channel
        channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
            "/tmp/cdds.LOG", escape(str(Path(tmp) / "dds.log")))
        init(0, iface)
        rx = Native(0, TOPICS["low"])
        rx.record_gait = True
        client = make_backend(report)
        saved = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            settings = termios.tcgetattr(fd)
            settings[0] &= ~termios.IXON
            termios.tcsetattr(fd, termios.TCSANOW, settings)
            prepare(client, rx, cancelled, wait_key)
            trial(client, rx, report, cancelled, **request)
            report["sustained_1cm_s"] = sustained_cm(report)
            print(f"已停稳。{report['reason']}，发令 {report['elapsed_s']:.2f} 秒，"
                  f"停车前末帧 {report['at_stop_cm']:+.2f} cm，停稳后 {report['back_cm']:+.2f} cm"
                  f"（正为后退，负为前移），侧移 {report['side_cm']:+.2f} cm。")
            if report.get("stop_detail"):
                print("触发停车的反馈值", report["stop_detail"])
            if report["sustained_1cm_s"] is not None:
                print(f"发令后 {report['sustained_1cm_s']:.3f} 秒，里程计退距持续达到 1 cm。")
            else:
                print("发令期间里程计未记录到持续 1 cm 的后退。")
            if not cancelled():
                print("按停稳后机身相对固定参照物的位置判断。单按 0 看不清、1 后退、2 原地踏步、3 前移。等待 15 秒跳过。")
                if select.select([fd], [], [], 15.)[0] and not shutdown:
                    report["observed"] = OBSERVATIONS.get(os.read(fd, 1), "UNKNOWN")
            print(assessment(report))
        except Exception as exc:
            report["error"] = str(exc)
            raise SystemExit(str(exc)) from exc
        finally:
            termios.tcsetattr(fd, termios.TCSAFLUSH, saved)
            save(output, report)
            print("记录已保存", output)


if __name__ == "__main__":
    main()
