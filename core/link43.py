"""Single-writer latest-frame rings over anonymous Linux file descriptors. No SDK dependency."""

from __future__ import annotations

import os
import struct

from wire43 import cdr_header

SLOTS = 5
CAP = {"camera": 2048 * 1024, "lidar": 4096 * 1024}
HEADER = struct.Struct("<QddqI")
INDEX = struct.Struct("<Q")


def allocate(role):
    fd = os.memfd_create("as2_" + role, os.MFD_CLOEXEC)
    os.ftruncate(fd, INDEX.size + SLOTS * (HEADER.size + CAP[role]))
    return fd


def slot(role, seq):
    return INDEX.size + (seq % SLOTS) * (HEADER.size + CAP[role])


def put(fd, role, seq, t, cloud_rx, ns, data):
    if not 0 < len(data) <= CAP[role] or seq < 1:
        raise ValueError("invalid packet size")
    loc = slot(role, seq)
    # Commit the sequence after all bytes are visible. The reader rechecks after copying.
    if os.pwrite(fd, bytes(HEADER.size), loc) != HEADER.size:
        raise IOError("ring clear")
    if os.pwrite(fd, data, loc + HEADER.size) != len(data):
        raise IOError("ring write")
    head = HEADER.pack(seq, t, cloud_rx, ns, len(data))
    if os.pwrite(fd, head, loc) != len(head):
        raise IOError("ring commit")
    if os.pwrite(fd, INDEX.pack(seq), 0) != INDEX.size:
        raise IOError("ring update")


def fetch(fd, role, seq):
    if not seq:
        return None
    loc = slot(role, seq)
    h = os.pread(fd, HEADER.size, loc)
    n, t, c, ns, size = HEADER.unpack(h)
    if n != seq or not 0 < size <= CAP[role]:
        return None
    raw = os.pread(fd, size, loc + HEADER.size)
    if len(raw) != size or os.pread(fd, HEADER.size, loc) != h:
        return None
    return t, c, ns, raw


def latest(fds, prev):
    i = INDEX.unpack(os.pread(fds["camera"], INDEX.size, 0))[0]
    if i <= prev:
        return None
    a = fetch(fds["camera"], "camera", i)
    b = fetch(fds["lidar"], "lidar", i)
    if not a or not b:
        return None
    t, c, _, jpg = a
    if b[0] != c or b[1] != c or not 0 <= t - c <= 0.050 or b[2] <= 0:
        raise ValueError("invalid trigger association")
    return i, t, c, b[2], jpg, b[3]


def unpack(raw, *, with_fields=False):
    """ROS 2 final CDR1/CDR2 PointCloud2. Reject changes before accessing packed XYZ."""
    rep = int.from_bytes(raw[:2], "big")
    if rep not in (0, 1, 6, 7):
        raise ValueError("unsupported CDR representation")
    endian = "<" if rep in (1, 7) else ">"
    ns, frame = cdr_header(raw)
    if frame != "hesai_lidar" or ns <= 0:
        raise ValueError("unexpected stamp/frame")
    u = struct.Struct(endian + "I")
    i = 16 + u.unpack_from(raw, 12)[0]

    def take():
        nonlocal i
        i = (i + 3) & ~3
        v = u.unpack_from(raw, i)[0]
        i += 4
        return v

    height = take()
    width = take()
    if rep in (6, 7):
        dl = take()
        until = i + dl
    n = take()
    if not 3 <= n <= 48:
        raise ValueError("field count")
    fields = {}
    for _ in range(n):
        count = take()
        if not 1 < count < 129 or raw[i + count - 1] != 0:
            raise ValueError("bad field name")
        name = raw[i : i + count - 1].decode("ascii")
        i += count
        off = take()
        kind = raw[i]
        i += 1
        if name in fields:
            raise ValueError("duplicate field")
        fields[name] = (off, kind, take())
    if rep in (6, 7) and i != until:
        raise ValueError("DHEADER")
    be = raw[i]
    i += 1
    step, row, size = take(), take(), take()
    if not (
        be in (0, 1)
        and height
        and width
        and step >= 12
        and row >= width * step
        and size == row * height
        and i + size + 1 <= len(raw) <= i + size + 4
        and raw[i + size] in (0, 1)
    ):
        raise ValueError("bad PointCloud2 dimensions")
    offsets = []
    for axis in "xyz":
        if axis not in fields:
            raise ValueError("missing axis")
        off, kind, num = fields[axis]
        if kind != 7 or num != 1 or off + 4 > step:
            raise ValueError("expected scalar float32")
        offsets.append(off)
    if min(abs(a - b) for a, b in zip(sorted(offsets), sorted(offsets)[1:])) < 4:
        raise ValueError("overlapping XYZ")
    record = ns, height, width, step, row, bool(be), tuple(offsets), memoryview(raw)[i : i + size]
    return (*record, fields) if with_fields else record


def verify(raw, message):
    """Cross-check the fast path against a decoded SDK message, including every payload byte."""
    ns, h, w, step, row, be, offs, data = unpack(raw)
    f = {x.name: x.offset for x in message.fields}
    t = message.header.stamp
    if (ns, h, w, step, row, be, offs) != (
        t.sec * 1000000000 + t.nanosec,
        message.height,
        message.width,
        message.point_step,
        message.row_step,
        bool(message.is_bigendian),
        tuple(f[x] for x in "xyz"),
    ) or data != bytes(message.data):
        raise ValueError("CDR / SDK disagreement")


def xyz(raw, expected):
    import numpy as np

    ns, h, w, step, row, be, offs, data = unpack(raw)
    if ns != expected:
        raise ValueError("point cloud stamp mismatch")
    cols = [
        np.ndarray((h, w), dtype=">f4" if be else "<f4", buffer=data, offset=o, strides=(row, step)).reshape(
            -1
        )
        for o in offs
    ]
    return np.column_stack(cols).astype(np.float32, copy=False)
