"""AS2 receive-only helpers. Camera JPEG requests and PointCloud2 subscriptions only."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PC_TYPE = "sensor_msgs::msg::dds_::PointCloud2_"
FORMATS = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 8: "d"}


def save(path, item):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def emit(log, **row):
    log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def cloud_details(m):
    """Inspect the SDK-decoded bytes without presuming axis directions, units or sensor model."""
    w, h, ps, rs = map(int, (m.width, m.height, m.point_step, m.row_step))
    if min(w, h, ps) < 1 or rs < w * ps or len(m.data) < rs * h:
        raise ValueError("invalid dimensions / row stride")
    raw = bytes(m.data)
    order = ">" if m.is_bigendian else "<"
    fields = {}
    for f in m.fields:
        if f.name in fields or f.datatype not in FORMATS or f.count < 1 or f.offset < 0:
            raise ValueError("unknown, duplicate or empty field")
        fmt = order + FORMATS[f.datatype]
        if f.offset + struct.calcsize(fmt) * f.count > ps:
            raise ValueError("point field beyond stride")
        fields[f.name] = {"offset": f.offset, "datatype": f.datatype, "count": f.count}
    if not all(k in fields and fields[k]["count"] == 1 and fields[k]["datatype"] in (7, 8) for k in "xyz"):
        raise ValueError("missing float XYZ")
    axes = [
        (struct.Struct(order + FORMATS[fields[k]["datatype"]]).unpack_from, fields[k]["offset"])
        for k in "xyz"
    ]
    step = max(1, math.ceil(w * h / 4096))
    checked = finite = nonzero = 0
    for i in range(0, w * h, step):
        checked += 1
        off = (i // w) * rs + (i % w) * ps
        point = [read(raw, off + offset)[0] for read, offset in axes]
        if all(map(math.isfinite, point)):
            finite += 1
            if any(point):
                nonzero += 1
    out = {
        "frame_id": m.header.frame_id,
        "width": w,
        "height": h,
        "points": w * h,
        "point_step": ps,
        "row_step": rs,
        "big_endian": bool(m.is_bigendian),
        "bytes": len(raw),
        "fields": fields,
        "xyz_samples": checked,
        "xyz_finite": finite,
        "xyz_finite_nonzero": nonzero,
        "r1_float32_xyz": all(fields[k]["datatype"] == 7 for k in "xyz"),
    }
    ring = fields.get("ring")
    if ring and ring["count"] == 1 and ring["datatype"] <= 6:
        read = struct.Struct(order + FORMATS[ring["datatype"]]).unpack_from
        ids = {read(raw, (i // w) * rs + (i % w) * ps + ring["offset"])[0] for i in range(w * h)}
        out["ring_values"] = {"distinct": len(ids), "min": min(ids), "max": max(ids)}
    return out


def cdr_header(payload):
    # Only the standard Time + frame_id prefix of a final ROS 2 PointCloud2 is required here.
    # Other representations are decoded with the Unitree SDK.
    rep = int.from_bytes(payload[:2], "big")
    if rep not in (0, 1, 6, 7) or len(payload) < 17:
        raise ValueError("unhandled CDR representation")
    endian = "<" if rep in (1, 7) else ">"
    sec, nsec, length = struct.unpack_from(endian + "iII", payload, 4)
    if (
        nsec >= 1000000000
        or not 1 <= length <= 4096
        or len(payload) < 16 + length
        or payload[15 + length] != 0
    ):
        raise ValueError("invalid time/frame prefix")
    return sec * 1000000000 + nsec, payload[16 : 15 + length].decode("utf8")


def stamp(m):
    return (int(m.header.stamp.sec) * 1000000000 + int(m.header.stamp.nanosec), m.header.frame_id)


def qos():
    from cyclonedds.qos import Policy, Qos

    return Qos(Policy.Reliability.BestEffort, Policy.Durability.Volatile, Policy.History.KeepLast(4))
