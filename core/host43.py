"""AS2 read-only RGB / LiDAR comparison. Use R3.1 project Python."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path


from wire43 import save

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def num(p):
    try:
        return int(Path(p).read_text().strip())
    except (ValueError, OSError):
        return None


def counters(iface):
    row = {}
    for k in [
        "rx_packets",
        "rx_bytes",
        "rx_errors",
        "rx_crc_errors",
        "rx_length_errors",
        "rx_dropped",
        "rx_missed_errors",
        "rx_fifo_errors",
        "tx_errors",
    ]:
        row[k] = num(f"/sys/class/net/{iface}/statistics/{k}")
    try:
        lines = Path("/proc/net/snmp").read_text().splitlines()
        for header, data in zip(lines[::2], lines[1::2]):
            group, *names = header.split()
            grp, *values = data.split()
            if grp != group:
                continue
            for n, v in zip(names, values):
                if (
                    group == "Udp:" and n in ("RcvbufErrors", "InErrors", "InCsumErrors", "SndbufErrors")
                ) or (group == "Ip:" and n in ("ReasmFails", "ReasmTimeout", "InDiscards")):
                    row["host_" + group[:-1] + "_" + n] = int(v)
    except (ValueError, OSError):
        pass
    return row


def diff(old, new):
    return {k: v - old[k] for k, v in new.items() if old.get(k) is not None and v is not None}


def nic(iface):
    x = {
        "interface": iface,
        "carrier": num(f"/sys/class/net/{iface}/carrier"),
        "speed_mbps": num(f"/sys/class/net/{iface}/speed"),
        "rmem_max": num("/proc/sys/net/core/rmem_max"),
        "mtu": num(f"/sys/class/net/{iface}/mtu"),
    }
    if shutil.which("ip"):
        r = subprocess.run(["ip", "-o", "-4", "addr", "show", "dev", iface], capture_output=True, text=True)
        x["has_ipv4"] = bool(r.stdout.strip()) if r.returncode == 0 else None
    return x


def start_worker(args, role, dest, ch=None, buf=None):
    cmd = [
        sys.executable,
        "-I",
        "-S",
        "-u",
        str(HERE / "rx43.py"),
        role,
        "--out",
        str(dest),
        "--domain",
        str(args.domain),
        "--interface",
        args.interface,
    ]
    if getattr(args, "calibrate_time", False):
        cmd.append("--independent")
    if args.sdk_root:
        cmd += ["--sdk", str(args.sdk_root.expanduser().resolve())]
    if ch is not None:
        cmd += ["--fd", str(ch.fileno()), "--buf", str(buf)]
    env = {
        k: os.environ[k] for k in ("HOME", "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ") if k in os.environ
    }
    return subprocess.Popen(
        cmd, env=env, stdin=subprocess.DEVNULL, pass_fds=(ch.fileno(), buf) if ch is not None else ()
    )


def stop(children):
    for child in children.values():
        if child.poll() is None:
            child.terminate()
    for child in children.values():
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def loadmeta(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def exception_site(exc, seq):
    """Preserve call sites without serializing inputs, exception text or locals."""
    import traceback
    stack = traceback.extract_tb(exc.__traceback__)
    return dict(type=type(exc).__name__, seq=seq, stack=[
        dict(file=Path(f.filename).name, line=f.lineno, function=f.name)
        for f in stack[-12:]])


def record(args, dest, tap):
    seconds = args.seconds
    print("等待 AS2 相机和点云就绪，按 q 退出。", flush=True)
    a, b = socket.socketpair(type=socket.SOCK_DGRAM)
    children = {}
    from link43 import allocate

    fds = {role: allocate(role) for role in ("camera", "lidar")}
    before = {}
    after = {}
    start = end = None
    issue = None
    fault = None
    try:
        children["camera"] = start_worker(args, "camera", dest, a, fds["camera"])
        children["lidar"] = start_worker(args, "lidar", dest, b, fds["lidar"])
        if a:
            a.close()
            b.close()
        deadline = time.monotonic() + 15.0
        while not all((dest / (k + ".ready")).exists() for k in children):
            if any(c.poll() is not None for c in children.values()):
                raise RuntimeError("WORKER_EXITED_BEFORE_READY")
            if time.monotonic() > deadline:
                raise RuntimeError("STARTUP_TIMEOUT")
            time.sleep(0.025)
        start = time.monotonic() + 0.25
        end = start + (seconds or 1e12)
        save(dest / "window.json", {"start": start, "end": end})
        time.sleep(max(0, start - time.monotonic()))
        print(
            "开始观测，保持机器狗静止。"
            if args.mode == "observe"
            else "自动跟随已启用。通过检查后会自行起步，S 取消。"
            if getattr(args, "auto_follow", False)
            else "开始采集，等待现场操作员确认。确认后才会跟随。",
            flush=True,
        )
        before = counters(args.interface)
        met = False
        while time.monotonic() < end:
            if any(c.poll() is not None for c in children.values()) and end - time.monotonic() > 0.03:
                raise RuntimeError("EARLY_EXIT")
            previous = getattr(tap, "last", None)
            tap.poll(fds, start, end)
            if tap.done and not met:
                met = True
                end = min(end, time.monotonic() + 0.18)
                save(dest / "finish.json", {"end": end})
                save(dest / "window.json", {"start": start, "end": end})
                print("正在结束传感器采集。", flush=True)
            if getattr(tap, "last", None) == previous:
                reader = getattr(tap, "reader", None)
                if not hasattr(reader, "wait_ready"):
                    time.sleep(0.003)
        if getattr(tap, "panel", None):
            tap.panel.cancel()
        after = counters(args.interface)
        while time.monotonic() < end + 5 and any(c.poll() is None for c in children.values()):
            time.sleep(0.05)
        if any(c.poll() is None for c in children.values()):
            issue = "STOP_TIMEOUT"
        if getattr(args, "calibrate_time", False):
            tap.drain(fds, start, end)
    except KeyboardInterrupt:
        issue = "INTERRUPTED"
    except Exception as e:
        issue = type(e).__name__
        fault = exception_site(e, getattr(tap, "last", None))
    finally:
        if a:
            a.close()
            b.close()
        if getattr(tap, "panel", None):
            try:
                if fault and hasattr(tap.panel, "capture_error"):
                    tap.panel.capture_error()
                else:
                    tap.panel.cancel()
            except Exception:
                pass
        if fault:
            print("采集异常", fault, flush=True)
        if before and not after:
            after = counters(args.interface)
        if getattr(tap,"reader",None) is not None:tap.reader.close()
        stop(children)
        for f in fds.values():
            os.close(f)
    codes = {k: c.returncode for k, c in children.items()}
    if start is None:
        start = 0
        end = seconds
    cloud = loadmeta(dest / "lidar.json")
    cam = loadmeta(dest / "camera.json")
    return dict(
        duration_s=max(0.0, min(time.monotonic(), end) - start) if start else 0,
        codes=codes,
        counters_delta=diff(before, after),
        problem=issue,
        fault66=fault,
        decoder_ok=cloud.get("sdk_decoder_crosscheck"),
        camera_ok=bool(cam),
        finished=not issue and not any(codes.values()),
    )


def run_isolated(args, role, dest):
    child = start_worker(args, role, dest)
    try:
        if child.wait(timeout=90):
            raise RuntimeError("子进程执行失败 " + role)
    finally:
        stop({role: child})
