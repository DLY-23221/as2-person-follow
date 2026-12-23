"""Parent end of a private Unix socket. The parent never imports the SDK."""

from __future__ import annotations

import json
import os
import select
import socket
import subprocess
import sys
import time
from pathlib import Path

from limits6 import FRAME_MAX

HERE = Path(__file__).resolve().parent


def start(args, out, role, peer=None):
    cmd = [
        sys.executable,
        "-I",
        "-S",
        "-u",
        str(HERE / "sport56.py"),
        role,
        "--out",
        str(out),
        "--interface",
        args.interface,
        "--domain",
        str(args.domain),
        "--state",
        args.state,
    ]
    if role == "follow":
        cmd.append("--window-low")
        if getattr(args, "max_forward", 0.30) != 0.30:
            cmd.extend(["--max-forward", str(args.max_forward)])
        if getattr(args, "auto_follow", False):
            cmd.append("--auto-follow")
            if getattr(args, "auto_low", False):
                cmd.append("--auto-low")
            if getattr(args, "auto_search", False):
                cmd.append("--auto-search")
                if getattr(args, "search_step", False):
                    cmd.append("--search-step")
            if getattr(args, "allow_sidestep", False):
                cmd.append("--allow-sidestep")
            if getattr(args, "allow_reverse", False):
                cmd.append("--allow-reverse")
                if getattr(args, "rear_trail", False):
                    cmd.append("--rear-trail")
        if getattr(args, "brake_test", None):
            cmd.extend(["--brake-test", str(args.brake_test)])
        if getattr(args, "distance", 1.8) < 1.5:
            cmd += ["--short-goal", str(args.distance)]
    if args.sdk_root:
        cmd += ["--sdk", str(args.sdk_root.expanduser().resolve())]
    if peer is not None:
        cmd += ["--fd", str(peer.fileno())]
    env = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")
        if k in os.environ
    }
    return subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        pass_fds=(peer.fileno(),) if peer is not None else (),
    )


def check(args, out):
    job = start(args, out, "check")
    if job.wait(timeout=25):
        raise RuntimeError("AS2 SDK 自检失败")


class Panel:
    def __init__(self, args, out):
        if args.mode != ("follow" if args.live else "observe"):
            raise ValueError("实机与观察模式不一致")
        self.mode = args.mode
        self.out = out
        self.sock, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.sock.setblocking(False)
        self.screen = {}
        self.closed = False
        self.seq = 0
        self.displayed = None
        with peer:
            self.child = start(args, out, args.mode, peer)

    def send(self, op, **fields):
        if not self.closed:
            try:
                self.sock.send(
                    json.dumps(dict(op=op, **fields), allow_nan=False).encode()
                )
            except OSError as exc:
                self.sock.close()
                raise RuntimeError("AS2 运控子进程连接中断，请现场确认停稳") from exc

    def cancel(self):
        self.displayed = None
        self.send("cancel")

    def capture_error(self):
        self.displayed = None
        self.send("capture_error")

    def receive(self):
        if self.closed:
            return
        while True:
            try:
                b = self.sock.recv(8192)
            except BlockingIOError:
                break
            if not b:
                raise RuntimeError("AS2 状态或运控子进程已退出，请现场确认停稳")
            self.screen = json.loads(b)
        if self.child.poll() is not None:
            raise RuntimeError("AS2 运控进程意外结束")
        if self.screen and time.monotonic() - self.screen["t"] > 0.30:
            self.screen = {}

    def response(self, seq):
        # Reports are forced on frame arrival. Ignore periodic replies for older frames.
        # Keep the UI responsive if the child is waiting for a service call.
        until = time.monotonic() + 0.018
        while True:
            self.receive()
            if self.screen.get("seq") == seq:
                return self.screen
            left = until - time.monotonic()
            if left <= 0 or not select.select([self.sock], [], [], left)[0]:
                return {"seq": None, "why": "ACK_WAIT"}

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.sock.fileno() >= 0:
                try:
                    self.sock.send(b'{"op":"exit"}')
                    self.sock.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
            try:
                self.child.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                self.child.terminate()
                self.child.wait(timeout=4.0)
        finally:
            self.sock.close()

    def push(self, p, tc):
        self.seq = p["seq"]
        self.send("frame", data=dict(p, t=tc))
        response = self.response(self.seq)
        self.displayed = dict(task=p["task"], track=p["track"], t=tc, seq=self.seq)
        return response

    def click(self, op, seen):
        self.receive()
        s = self.screen
        p = self.displayed
        now = time.monotonic()
        if (
            self.mode != "follow"
            or not sys.stdin.isatty()
            or not seen
            or p != seen
            or s.get("active", True)
            or s.get("seq") != self.seq
            or not 0 <= now - p["t"] < FRAME_MAX
            or not 0 <= now - s["t"] < FRAME_MAX
        ):
            return False
        if (
            op == "start"
            and s.get("why") in ("READY", "STABILIZING")
            and s.get("can_start") is True
            and p.get("track") is not None
        ):
            self.send("start", task=p["task"], track=p["track"], seq=self.seq, t=now)
        elif op == "low" and s.get("can_low") and s.get("why") == "NEED_LOW":
            self.send("low", seq=self.seq, t=now)
        else:
            return False
        self.displayed = None
        return True
