"""Independent AS2 sensor processes. No actuator or cloud-model clients."""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import socket
import struct
import sys
import tempfile
import time
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from link43 import put, verify
from wire43 import cdr_header, cloud_details, emit, qos, save, stamp

NOTIFY = struct.Struct("!Qd")
PC_NAME = "rt/utlidar/cloud_livox_mid360"


def own_drops():
    """Sum only drop counters belonging to the probe's own sockets. Never log addresses."""
    try:
        fds = set()
        for f in Path("/proc/self/fd").iterdir():
            try:
                t = os.readlink(f)
            except OSError:
                continue
            if t.startswith("socket:["):
                fds.add(t[8:-1])
        drops = []
        for tbl in ("udp", "udp6"):
            path = Path("/proc/self/net") / tbl
            if not path.is_file():
                continue
            for l in path.read_text().splitlines()[1:]:
                cols = l.split()
                if len(cols) > 12 and cols[9] in fds:
                    drops.append(int(cols[-1]))
        return sum(drops) if drops else None
    except (OSError, ValueError):
        return None


def gate(a):
    before = own_drops()
    (a.out / (a.role + ".ready")).touch()
    limit = time.monotonic() + 20
    p = a.out / "window.json"
    while not p.exists():
        if time.monotonic() > limit:
            raise TimeoutError("start barrier timed out")
        time.sleep(0.01)
    win = json.loads(p.read_text())
    start, end = win["start"], win["end"]
    if start > time.monotonic():
        time.sleep(max(0, start - time.monotonic()))
    return start, end, before


def adjusted_end(out, deadline):
    # Called in both sensor processes, including while waiting for a trigger.
    p = out / "finish.json"
    if p.is_file():
        return min(deadline, float(json.loads(p.read_text())["end"]))
    return deadline


def next_fresh(sock, deadline, out):
    while time.monotonic() < deadline:
        deadline = adjusted_end(out, deadline)
        if time.monotonic() >= deadline:
            return None
        ready = select.select([sock], [], [], min(0.08, max(0.0, deadline - time.monotonic())))[0]
        if not ready:
            continue
        msg = None
        while True:
            try:
                buf = sock.recv(128)
            except BlockingIOError:
                break
            if not buf:
                return None
            if len(buf) == NOTIFY.size:
                msg = NOTIFY.unpack(buf)
        if msg and 0 <= time.monotonic() - msg[1] <= 0.030:
            return msg
    return None


def camera_loop(a, client, sock, lo, hi):
    last = None
    with (a.out / "camera.jsonl").open("x", buffering=1) as log:
        while time.monotonic() < hi:
            hi = adjusted_end(a.out, hi)
            origin = next_fresh(sock, hi, a.out)
            if origin is None:
                break
            seq, tc = origin
            begin = time.monotonic()
            if begin >= adjusted_end(a.out, hi) or begin - tc > 0.030:
                continue
            code, buf = client.GetImageSample()
            rx = time.monotonic()
            picture = bytes(buf) if not code and buf is not None else b""
            if code:
                state = "RPC_ERROR"
            elif picture[:2] != bytes((255, 216)):
                state = "INVALID"
            elif picture == last:
                state = "REPEATED"
            else:
                state = "NEW"
                last = picture
                if rx <= hi and rx - tc <= 0.05:
                    put(a.buf, "camera", seq, rx, tc, 0, picture)
            emit(
                log,
                start=begin,
                t=rx,
                state=state,
                code=int(code),
                bytes=len(picture),
                request_ms=round(1000 * (rx - begin), 4),
                source_seq=seq,
                trigger_wait_ms=round(1000 * (begin - tc), 4),
            )


def free_camera(a, client, hi):
    """Independent poller. No LiDAR trigger. Publish unique, complete JPEGs."""
    last = None
    seq = 0
    with (a.out / "camera.jsonl").open("x", buffering=1) as log:
        while time.monotonic() < hi:
            hi = adjusted_end(a.out, hi)
            begin = time.monotonic()
            if begin >= hi:
                break
            code, buf = client.GetImageSample()
            rx = time.monotonic()
            picture = bytes(buf) if not code and buf is not None else b""
            state = (
                "RPC_ERROR"
                if code
                else "INVALID"
                if picture[:2] != bytes((255, 216))
                else "REPEATED"
                if picture == last
                else "LATE"
                if rx > hi
                else "NEW"
            )
            if state == "NEW":
                seq += 1
                last = picture
                put(a.buf, "camera", seq, rx, begin, 0, picture)
            emit(
                log,
                start=begin,
                t=rx,
                state=state,
                code=int(code),
                request_ms=round((rx - begin) * 1000, 3),
                source_seq=seq if state == "NEW" else None,
                bytes=len(picture),
                independent=True,
            )
            time.sleep(max(0, min(0.032, begin + 0.032 - time.monotonic())))


def camera(a, rt, sock, init, client_type):
    from unitree_sdk2py.core import channel

    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
        "/tmp/cdds.LOG", escape(str(rt / "dds.log"))
    )
    init(a.domain, a.interface)
    client = client_type()
    client.SetTimeout(1.0)
    client.Init()
    lo, hi, drops = gate(a)
    if a.independent:
        free_camera(a, client, hi)
    else:
        camera_loop(a, client, sock, lo, hi)
    save(
        a.out / "camera.json",
        {"own_udp_drops_before": drops, "own_udp_drops_after": own_drops(), "timeout_s": 1.0},
    )


def lidar(a, sock):
    from host43 import counters, diff
    from cyclonedds._clayer import ddspy_take
    from cyclonedds.core import Listener
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

    os.environ["CYCLONEDDS_URI"] = (
        f'<CycloneDDS><Domain id="{a.domain}"><General><Interfaces>'
        f'<NetworkInterface name="{a.interface}"/></Interfaces></General>'
        '<Internal><SocketReceiveBufferSize min="default" max="10MB"/></Internal></Domain></CycloneDDS>'
    )
    dp = DomainParticipant(a.domain)
    metadata = {
        "selected": PC_NAME,
        "dds_reported_lost": 0,
        "header_errors": 0,
        "decoded_samples": [],
        "signal_drops": 0,
    }

    def lost(reader, status):
        metadata["dds_reported_lost"] = int(status.total_count)

    listener = Listener(on_sample_lost=lost)
    topic = Topic(dp, PC_NAME, PointCloud2_)
    reader = DataReader(dp, topic, qos=qos(), listener=listener)

    def take():
        batch = ddspy_take(reader._ref, 4)
        if isinstance(batch, int):
            raise RuntimeError(f"DDS take code {batch}")
        return batch

    # Give the endpoints a bounded discovery window, drain any queued samples before scoring.
    deadline = time.monotonic() + 4.0
    initial_ok = False
    while time.monotonic() < deadline:
        check = next((p for p, i in take() if i.valid_data), None)
        if check is not None:
            verify(check, PointCloud2_.deserialize(check))
            initial_ok = True
            break
        time.sleep(0.004)
    metadata["sdk_decoder_crosscheck"] = initial_ok
    lo, hi, base = gate(a)
    metadata["own_udp_drops_before"] = base
    warm_lost = metadata["dds_reported_lost"]
    baseline = counters(a.interface)
    previous = None
    take()
    seq = 0
    kept = {}
    with (a.out / "cloud.jsonl").open("x", buffering=1) as output:
        while time.monotonic() < hi:
            hi = adjusted_end(a.out, hi)
            if time.monotonic() >= hi:
                break
            batch = take()
            if not batch:
                time.sleep(0.002)
                continue
            for raw, info in batch:
                t = time.monotonic()
                if not info.valid_data or not lo <= t < hi:
                    continue
                if not initial_ok:
                    verify(raw, PointCloud2_.deserialize(raw))
                    initial_ok = True
                    metadata["sdk_decoder_crosscheck"] = True
                    continue
                seq += 1
                try:
                    ns, frame = cdr_header(raw)
                except (ValueError, struct.error):
                    try:
                        ns, frame = stamp(PointCloud2_.deserialize(raw))
                    except Exception:
                        ns, frame = None, None
                        metadata["header_errors"] += 1
                if not a.independent and sock is not None and ns and frame == "hesai_lidar":
                    try:
                        sock.send(NOTIFY.pack(seq, t))
                    except (BlockingIOError, BrokenPipeError, ConnectionError, OSError):
                        metadata["signal_drops"] += 1
                if ns and ns > 0 and frame == "hesai_lidar":
                    put(a.buf, "lidar", seq, t, t, ns, raw)
                # Publish first. Take a network snapshot only at a discontinuity,
                # even if a later exception prevents the final lidar.json write.
                note = {}
                if previous is not None:
                    elapsed = t - previous[0]
                    delta = (ns - previous[1])*1e-9 if ns and previous[1] else 0.
                    if max(elapsed,delta) >= .15:
                        drops = own_drops()
                        note["gap66"] = dict(receive_ms=round(1000*elapsed,3),
                            stamp_ms=round(1000*delta,3),
                            dds_lost=metadata["dds_reported_lost"]-warm_lost,
                            socket_drops=None if drops is None or base is None else drops-base,
                            since_start=diff(baseline,counters(a.interface)))
                previous = (t,ns)
                emit(output, t=t, seq=seq, frame=frame, stamp_ns=ns, cdr_bytes=len(raw), **note)
                if not kept:
                    kept["first"] = (seq, raw)
                kept["last"] = (seq, raw)
    metadata["own_udp_drops_after"] = own_drops()
    metadata["dds_reported_lost"] = max(0, metadata["dds_reported_lost"] - warm_lost)
    for seq, raw in kept.values():
        try:
            item = cloud_details(PointCloud2_.deserialize(raw))
        except Exception as e:
            item = {"error": type(e).__name__}
        metadata["decoded_samples"].append({"seq": seq, **item})
    save(a.out / "lidar.json", metadata)


def decode_cloud(raw, expected):
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

    m = PointCloud2_.deserialize(raw)
    ns, frame = stamp(m)
    if frame != "hesai_lidar" or ns != expected or ns <= 0:
        raise ValueError("unexpected frame/stamp")
    details = cloud_details(m)
    if not details["r1_float32_xyz"] or not details["xyz_finite_nonzero"]:
        raise ValueError("XYZ data invalid")
    details["stamp_ns"] = ns
    return details, bytes(m.data)


def test_valid():
    from cyclonedds._clayer import ddspy_take
    from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_

    fields = [PointField_(k, i * 4, 7, 1) for i, k in enumerate("xyz")]
    fields += [
        PointField_("intensity", 12, 7, 1),
        PointField_("ring", 16, 4, 1),
        PointField_("timestamp", 18, 8, 1),
    ]
    for be in (False, True):
        payload = b"".join(
            struct.pack((">" if be else "<") + "ffffHd", 1, 2, 3, 1, k, float(k)) for k in range(128)
        )
        m = PointCloud2_(
            Header_(Time_(50, 18), "hesai_lidar"), 1, 128, fields, be, 26, 26 * 128, payload, True
        )
        for v in (True, False):
            raw = m.serialize(use_version_2=v)
            verify(raw, PointCloud2_.deserialize(raw))
            ns, f = cdr_header(raw)
            detail, data = decode_cloud(raw, ns)
            assert ddspy_take and qos() and ns == 50000000018 and f == "hesai_lidar"
            assert detail["ring_values"]["distinct"] == 128 and data == payload
            try:
                decode_cloud(raw, ns + 1)
            except ValueError:
                pass
            else:
                raise AssertionError("unexpected stamp accepted")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=("camera", "lidar", "check"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--interface", required=True)
    p.add_argument("--domain", type=int, required=True)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--fd", type=int)
    p.add_argument("--buf", type=int)
    p.add_argument("--independent", action="store_true")
    a = p.parse_args()
    if not re.fullmatch("[A-Za-z0-9_.:-]{1,15}", a.interface):
        raise ValueError("Invalid interface")
    sys.path.insert(0, str(ROOT / "sdk"))
    import camera_worker

    with tempfile.TemporaryDirectory(dir=a.out, prefix=".runtime_") as folder:
        init, cl = camera_worker.load_sdk(Path(folder), a.sdk)
        if a.role == "check":
            test_valid()
            camera_worker.diagnostic(cl, ROOT / "tests/fixtures/sdk.jpg")
        else:
            socket.if_nametoindex(a.interface)
            with socket.socket(fileno=a.fd) as sock:
                sock.setblocking(False)
                if a.role == "camera":
                    camera(a, Path(folder), sock, init, cl)
                elif a.role == "lidar":
                    lidar(a, sock)


if __name__ == "__main__":
    main()
