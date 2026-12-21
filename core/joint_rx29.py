"""AS2 guide, LowState_ and motor index table. Read-only, stdlib + isolated SDK."""

import threading
import time
import math
from wire43 import emit

TOPIC = "rt/lowstate"
MOTOR_NAMES = tuple(
    f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")
)


def packet(msg, rx, info):
    q = [float(m.q) for m in msg.motor_state[:12]]
    if len(q) != 12 or not all(map(math.isfinite, q)):
        raise ValueError("INVALID_Q")
    return dict(
        t=rx,
        source_ns=int(info.source_timestamp),
        tick=int(msg.tick),
        publisher=int(info.publication_handle),
        q=q,
    )


class JointReader:
    def __init__(self, participant, out, meta):
        self.dp, self.path = participant, out / "joint_state29.jsonl"
        self.note = meta["joint_rx29"] = dict(
            topic=TOPIC, motor_order=list(MOTOR_NAMES), count=0, status="STARTING"
        )
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self.collect, daemon=True, name="as2-joints")

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.worker.join(timeout=1.0)

    def collect(self):
        try:
            from cyclonedds._clayer import ddspy_take
            from cyclonedds.qos import Policy, Qos
            from cyclonedds.sub import DataReader
            from cyclonedds.topic import Topic
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

            topic = Topic(self.dp, TOPIC, LowState_)
            qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(1), Policy.Durability.Volatile)
            reader = DataReader(self.dp, topic, qos=qos)
            self.note["status"] = "WAITING"
            with self.path.open("x", buffering=1) as fp:
                while not self.stop.wait(0.005):
                    data = ddspy_take(reader._ref, 1)
                    if isinstance(data, int):
                        raise RuntimeError("DDS_READ")
                    for raw, info in data:
                        t = time.monotonic()
                        if not info.valid_data:
                            continue
                        q = packet(LowState_.deserialize(raw), t, info)
                        emit(fp, **q)
                        self.note["count"] += 1
                        self.note["status"] = "RECEIVING"
        except Exception as exc:
            self.note.update(status="UNAVAILABLE", error=type(exc).__name__)
