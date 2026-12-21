"""Isolated AS2 high-state receiver and operator-enabled continuous following."""

from __future__ import annotations

import argparse
import json
import math
import re
import signal
import socket
import sys
import tempfile
import time
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "core")]
from wire43 import save
from drive56 import supervise
from service54 import inspect_service

TOPICS = {"low": "rt/lf/sportmodestate", "high": "rt/sportmodestate"}


def unpack(msg, t, source):
    q = msg.imu_state
    f = dict(
        t=t,
        source_ns=int(source),
        mode=int(msg.mode),
        error=int(msg.error_code),
        speed=math.hypot(*msg.velocity[:2]),
        vz=float(msg.velocity[2]),
        yaw=float(msg.yaw_speed),
        gyro=float(q.gyroscope[2]),
        heading=float(q.rpy[2]),
        roll=float(q.rpy[0]),
        pitch=float(q.rpy[1]),
        qnorm=math.hypot(*q.quaternion),
    )
    if not all(math.isfinite(x) for x in f.values()):
        raise ValueError("non-finite AS2 state")
    f.update(
        velocity=list(map(float, msg.velocity)),
        position=list(map(float, msg.position)),
        rpy=list(map(float, q.rpy)),
        quat=list(map(float, q.quaternion)),
        gyro_vec=list(map(float, q.gyroscope)),
    )
    for key in ("velocity", "position", "rpy", "quat", "gyro_vec"):
        if not all(math.isfinite(v) for v in f[key]):
            raise ValueError("Invalid measured pose")
    return f


class Native:
    """Keep only the newest sample. Never refresh by reusing a DDS source timestamp."""

    def __init__(self, domain, topic):
        from cyclonedds._clayer import ddspy_take
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.qos import Policy, Qos
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

        self.take = ddspy_take
        self.decode = SportModeState_.deserialize
        self.dp = DomainParticipant(domain)
        self.topic = Topic(self.dp, topic, SportModeState_)
        qos = Qos(
            Policy.Reliability.BestEffort,
            Policy.History.KeepLast(1),
            Policy.Durability.Volatile,
        )
        self.reader = DataReader(self.dp, self.topic, qos=qos)
        self.source = 0
        self.publisher = None
        self.repeats = 0

    def read(self):
        batch = self.take(self.reader._ref, 1)
        if isinstance(batch, int):
            raise RuntimeError("DDS_STATE_READ_ERROR")
        for buf, info in batch:
            if not info.valid_data:
                continue
            now = time.monotonic()
            ns = int(info.source_timestamp)
            pub = int(info.publication_handle)
            if (
                ns <= 0
                or pub <= 0
                or self.publisher not in (None, pub)
                or ns < self.source
            ):
                raise ValueError("AS2_STATE_SOURCE_CHANGED")
            if ns == self.source:
                self.repeats += 1
                continue
            self.source = ns
            self.publisher = pub
            msg = self.decode(buf)
            state = unpack(msg, now, ns)
            if getattr(self, "record_gait", False):
                state.update(gait_type=int(msg.gait_type), foot_force=list(map(int, msg.foot_force)))
            return state
        return None


def make_backend(metadata):
    from unitree_sdk2py.as2.sport.sport_client import SportClient

    c = SportClient()
    metadata["motion_client_created"] = True
    c.SetTimeout(0.25)
    c.Init()
    time.sleep(0.55)
    code, v = c.GetServerApiVersion()
    expected = c.GetApiVersion()
    metadata["version_check"] = dict(code=code, actual=v, expected=expected)
    if type(code) is not int or code != 0 or v != expected or expected != "1.0.0.1":
        raise RuntimeError("AS2_VERSION_MISMATCH")
    metadata["service_initial"] = inspect_service(c)
    c.SetTimeout(0.08)
    return c


def check_sdk():
    """Use the actual Python SDK codec and replace all DDS transmission and initialization."""
    from unittest.mock import patch

    from unitree_sdk2py.as2.sport.sport_client import SportClient
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__SportModeState_
    from unitree_sdk2py.idl.unitree_api.msg.dds_ import (
        Request_,
        Response_,
        ResponseHeader_,
        ResponseStatus_,
    )
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from unitree_sdk2py.rpc.client_stub import ClientStub
    from unitree_sdk2py.rpc.internal import RPC_API_ID_INTERNAL_API_VERSION
    from unitree_sdk2py.rpc.request_future import RequestFuture

    seen = []
    moves = []
    level = ["1"]

    def simulate(stub, rq, timeout):
        packet = Request_.deserialize(rq.serialize())
        api = packet.header.identity.api_id
        data = ""
        if api == RPC_API_ID_INTERNAL_API_VERSION:
            data = "1.0.0.1"
        elif api == 1034:
            data = json.dumps(
                dict(
                    fsm_id="3",
                    process_state="0",
                    fsm_name="NORMAL_WALK",
                    speed_level=level[0],
                )
            )
        elif api == 1015:
            assert json.loads(packet.parameter) == {"data": 0}
            level[0] = "0"
        elif api == 1008:
            moves.append(json.loads(packet.parameter))
        elif api != 1003:
            raise AssertionError(api)
        seen.append(api)
        rp = Response_(
            ResponseHeader_(packet.header.identity, ResponseStatus_(0)), data, []
        )
        future = RequestFuture()
        future.Ready(Response_.deserialize(rp.serialize()))
        return future

    with (
        patch.object(ClientStub, "Init", lambda self: None),
        patch.object(ClientStub, "SendRequest", simulate),
    ):
        client = SportClient()
        client.Init()
        assert client.GetServerApiVersion() == (0, "1.0.0.1")
        assert inspect_service(client)["blocked_by"] == ["NEED_LOW"]
        assert client.SpeedLevel(0) == 0
        assert inspect_service(client)["ready"]
        assert client.Move(0.12, 0.04, -0.12) == 0 and client.StopMove() == 0
        assert seen[-5:] == [1034, 1015, 1034, 1008, 1003]
        from tune63 import REVERSE_SPEED
        reverse_speeds = (-.05, -.075, -.08, -.10, -.12, -REVERSE_SPEED)
        for vx in reverse_speeds:
            assert client.Move(vx, 0., 0.) == 0 and client.StopMove() == 0
            assert seen[-2:] == [1008, 1003]
        assert moves == [{"x": 0.12, "y": 0.04, "z": -0.12}] + [
            {"x": vx, "y": 0., "z": 0.} for vx in reverse_speeds]
    sample = unitree_go_msg_dds__SportModeState_()
    sample.mode = 3
    sample.imu_state.quaternion[0] = 1.0
    sample.yaw_speed = 0.13
    sample.imu_state.rpy[2] = -0.31
    for v in (False, True):
        f = unpack(
            SportModeState_.deserialize(sample.serialize(use_version_2=v)), 1.0, 10
        )
        assert (
            f["mode"] == 3
            and abs(f["yaw"] - 0.13) < 0.00001
            and abs(f["heading"] + 0.31) < 0.00001
        )
    print(
        "R6 AS2 STATE_CODEC_OK / MOCK GetState + SpeedLevel(0) + Move(vx,vy,w) + "
        f"reverse x={','.join(map(str, reverse_speeds))} + StopMove OK / no DDS connection",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["check", "observe", "follow"])
    p.add_argument("--sdk", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--interface", required=True)
    p.add_argument("--domain", type=int, required=True)
    p.add_argument("--state", choices=TOPICS, default="low")
    p.add_argument("--fd", type=int)
    p.add_argument("--auto-follow", action="store_true")
    p.add_argument("--auto-low", action="store_true")
    p.add_argument("--auto-search", action="store_true")
    p.add_argument("--search-step", action="store_true")
    p.add_argument("--rear-trail", action="store_true")
    p.add_argument("--allow-reverse", action="store_true")
    p.add_argument("--allow-sidestep", action="store_true")
    p.add_argument("--window-low", action="store_true")
    p.add_argument("--short-goal", type=float)
    from limits6 import BRAKE_SPEEDS, FORWARD46

    from tune63 import FORWARD_PROFILES
    p.add_argument("--max-forward", type=float, choices=FORWARD_PROFILES, default=0.30)

    p.add_argument("--brake-test", type=float, choices=BRAKE_SPEEDS)
    a = p.parse_args()
    if a.brake_test is not None:
        p.error("No brake tests in R6.62")
    if a.auto_low and (
        not a.window_low or a.role != "follow" or not a.auto_follow or a.brake_test
    ):
        p.error("automatic low gear requires automatic following with no brake trial")
    if a.rear_trail and not (a.allow_reverse and a.auto_follow and a.role == "follow"):
        p.error("rear-trail requires automatic reverse")
    if a.allow_sidestep and not (a.auto_follow and a.role == "follow"):
        p.error("sidestep requires automatic follow")
    if a.auto_search and (a.role != "follow" or not a.auto_follow or a.brake_test):
        p.error("search requires automatic following, no brake tests")
    if a.brake_test and (a.role != "follow" or not a.auto_follow):
        p.error("brake mode requires an explicit follow task")
    if a.short_goal is not None and (
        a.role != "follow" or not 0.86 <= a.short_goal < 1.5
    ):
        p.error("invalid near goal")
    sys.path.insert(0, str(HERE.parent / "sdk"))
    import camera_worker

    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix=".sport_") as folder:
        init, _ = camera_worker.load_sdk(Path(folder), a.sdk)
        if a.role == "check":
            check_sdk()
            return
        if (
            not re.fullmatch("[A-Za-z0-9_.:-]{1,15}", a.interface)
            or not 0 <= a.domain <= 232
        ):
            raise ValueError("Invalid DDS parameters")
        from unitree_sdk2py.core import channel

        channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
            "/tmp/cdds.LOG", escape(str(Path(folder) / "dds.log"))
        )
        shutdown = []

        def end(sig, frame):
            shutdown.append(sig)

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, end)
        meta = dict(
            role=a.role,
            topic=TOPICS[a.state],
            observations=0,
            max_state_gap_s=0.0,
            move_count=0,
            stop_count=0,
            motion_client_created=False,
            automatic_stand_or_unlock=False,
            linear_requests=0,
        )
        try:
            with socket.socket(fileno=a.fd) as sock:
                socket.if_nametoindex(a.interface)
                init(a.domain, a.interface)
                native = Native(a.domain, meta["topic"])
                client = make_backend(meta) if a.role == "follow" else None
                from joint_rx29 import JointReader

                with JointReader(native.dp, a.out, meta):
                    supervise(
                        sock,
                        native,
                        client,
                        a.out,
                        meta,
                        lambda: bool(shutdown),
                        short_goal=a.short_goal,
                        max_forward=a.max_forward,
                        brake_test=a.brake_test,
                        auto_search=a.auto_search,
                        search_step=a.search_step,
                        allow_reverse=a.allow_reverse,
                        allow_sidestep=a.allow_sidestep,
                        rear_trail=a.rear_trail,
                        auto_low=a.auto_low,
                        auto_follow=a.auto_follow and a.role == "follow",
                        allow_low=a.role == "follow" and a.window_low,
                    )
        except Exception as exc:
            meta["worker_error"] = type(exc).__name__
            raise
        finally:
            save(a.out / "sport_summary.json", meta)


if __name__ == "__main__":
    main()
