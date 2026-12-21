"""Isolated camera-only process. Invoke via run.py using python -I -S."""

import argparse
import hashlib
import json
import platform
import re
import socket
import struct
import sys
import time
import zipfile
from pathlib import Path

LOCAL = Path(__file__).resolve().parent
VENDOR = LOCAL / "vendor"
HEADER = struct.Struct("!ddI")
WHEEL = "cyclonedds-0.10.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
SHA = {
    WHEEL: "1194b03377e7644c7fb7230dd19b85eb363699d179459bdc5486974ec8d0fc0e",
}


def load_sdk(directory, sdk=None):
    if (
        sys.platform != "linux"
        or sys.version_info[:2] != (3, 10)
        or platform.machine() != "x86_64"
        or platform.python_implementation() != "CPython"
    ):
        raise RuntimeError("此增量包适配 Ubuntu x86_64、CPython 3.10。请用当前项目 .venv/bin/python。")
    sys.path.insert(0, str(LOCAL))
    import discover

    discover.stage(directory, sdk)
    for name, expected in [(WHEEL, SHA[WHEEL])]:
        path = VENDOR / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("SDK 文件校验失败 " + name)
        with zipfile.ZipFile(path) as z:
            z.extractall(directory)
    sys.path.insert(0, str(directory))
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.video.video_client import VideoClient

    return ChannelFactoryInitialize, VideoClient


def diagnostic(client_type, fixture):
    """Only replace transmission. Exercise the SDK's genuine binary wire encoding."""
    from unittest.mock import patch

    from unitree_sdk2py.idl.unitree_api.msg.dds_ import (
        Request_,
        Response_,
        ResponseHeader_,
        ResponseStatus_,
    )
    from unitree_sdk2py.rpc.client_stub import ClientStub
    from unitree_sdk2py.rpc.request_future import RequestFuture

    raw = Path(fixture).read_bytes()

    def respond(stub, request, timeout):
        rq = Request_.deserialize(request.serialize())
        if rq.header.identity.api_id != 1001:
            raise RuntimeError("unexpected SDK API")
        rp = Response_(ResponseHeader_(rq.header.identity, ResponseStatus_(0)), "", list(raw))
        f = RequestFuture()
        f.Ready(Response_.deserialize(rp.serialize()))
        return f

    with (
        patch.object(ClientStub, "Init", lambda self: None),
        patch.object(ClientStub, "SendRequest", respond),
    ):
        c = client_type()
        c.Init()
        code, buf = c.GetImageSample()
    if code != 0 or bytes(buf) != raw:
        raise ValueError("SDK JPEG round-trip mismatch")
    print("SDK_IMPORT_OK / MOCK_RPC_JPEG_OK", len(raw), "bytes; no connection", flush=True)


def receive(client, conn, log):
    previous = None
    errors = 0
    serial = 0
    while True:
        start = time.monotonic()
        code, buf = client.GetImageSample()
        rx = time.monotonic()
        payload = bytes(buf) if code == 0 and buf is not None else b""
        state = (
            "RPC_ERROR"
            if code != 0
            else ("EMPTY" if not payload else ("REPEATED" if payload == previous else "NEW"))
        )
        if state == "NEW":
            serial += 1
        row = {
            "t_rx": rx,
            "request_ms": round(1000 * (rx - start), 3),
            "code": int(code),
            "state": state,
            "n_bytes": len(payload),
            "serial": serial,
        }
        log.write(json.dumps(row) + "\n")
        if state != "NEW":
            errors += 1
            if errors == 1 or errors % 15 == 0:
                print("camera", state, "code", code, "consecutive", errors, flush=True)
            time.sleep(0.04)
            continue
        previous = payload
        errors = 0
        conn.sendall(HEADER.pack((start + rx) / 2, rx, len(payload)))
        conn.sendall(payload)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--check", type=Path)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--fd", type=int)
    p.add_argument("--log", type=Path)
    p.add_argument("--interface")
    p.add_argument("--domain", type=int, default=0)
    p.add_argument("--timeout", type=float, default=0.65)
    args = p.parse_args()
    initialize, client_type = load_sdk(args.runtime, args.sdk)
    if args.check:
        return diagnostic(client_type, args.check)
    if args.fd is None or not args.interface or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,15}", args.interface):
        raise ValueError("无效相机 IPC 参数或网卡名称")
    socket.if_nametoindex(args.interface)
    print(
        f"CAMERA_SDK_OK   interface={args.interface}   domain={args.domain}   service=videohub",
        flush=True,
    )
    # Direct the SDK's diagnostic trace to this process's private temporary dir.
    from xml.sax.saxutils import escape

    from unitree_sdk2py.core import channel

    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
        "/tmp/cdds.LOG", escape(str(args.runtime / "cdds.log"))
    )
    with (
        socket.socket(fileno=args.fd) as conn,
        args.log.open("x", encoding="utf-8", buffering=1) as f,
    ):
        initialize(args.domain, args.interface)
        client = client_type()
        client.SetTimeout(args.timeout)
        client.Init()
        try:
            receive(client, conn, f)
        except (ConnectionResetError, BrokenPipeError):
            return


if __name__ == "__main__":
    main()
