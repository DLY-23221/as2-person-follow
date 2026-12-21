"""Numeric input for exact near-check replay, after the original floating-point gates.

The filter works on a table of bin counts. Store the table, the exact subset
eligible after body masking and RGB protection, and the original grid counts.
Do not re-quantize the 3-D scene, load an image or infer a replacement floor.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from echo63 import SHAPE, decide


def sparse(a):
    a = a.ravel()
    sel = np.flatnonzero(a)
    return [sel.tolist(), a[sel].astype(np.int32).tolist()]


def dense(blob, shape):
    n = int(np.prod(shape))
    if not isinstance(blob, list) or len(blob) != 2:
        raise ValueError("近场计数编码错误")
    i, v = blob
    if not isinstance(i, list) or not isinstance(v, list) or len(i) != len(v) or len(v) > n:
        raise ValueError("近场计数长度错误")
    a = np.zeros(n, np.int32)
    if i:
        i, v = np.asarray(i), np.asarray(v)
        if (
            i.ndim != 1
            or v.ndim != 1
            or i.dtype.kind not in "iu"
            or v.dtype.kind not in "iu"
            or (i < 0).any()
            or (i >= n).any()
            or (i[1:] <= i[:-1]).any()
            or (v <= 0).any()
            or (v > 250000).any()
            or v.sum() > 250000
        ):
            raise ValueError("近场计数值越界")
        a[i] = v
    return a.reshape(shape)


def pack(inputs, plane, positive, data, pre_counts, ground):
    src, _, hit = data
    eligible = positive.copy()
    eligible[src[hit]] = False
    ids = inputs["ids"][eligible[inputs["ix"]]]
    usable = np.bincount(ids, minlength=int(np.prod(SHAPE)))
    return {
        "v": 1,
        "plane": [float(v) for v in plane],
        "hist": sparse(inputs["now"]),
        "usable": sparse(usable),
        "support": sparse(inputs["ground"]),
        "before": sparse(pre_counts),
        "floor_bits": np.packbits(ground).tobytes().hex(),
    }


def decode(packet):
    from path6 import N

    if packet.get("v") != 1:
        raise ValueError("不支持的近场数据版本")
    p = np.asarray(packet["plane"], float)
    if (
        p.shape != (3,)
        or not np.isfinite(p).all()
        or not -0.70 < p[2] < -0.18
        or np.linalg.norm(p[:2]) > 0.23
    ):
        raise ValueError("地面参数异常")
    now = dense(packet["hist"], SHAPE)
    usable = dense(packet["usable"], SHAPE)
    if (usable > now).any():
        raise ValueError("可扣除点数超限")
    support = dense(packet["support"], SHAPE[:2]).astype(np.float32)
    counts = dense(packet["before"], (N, N))
    bits = packet["floor_bits"]
    if type(bits) != str or len(bits) != 2 * ((N * N + 7) // 8):
        raise ValueError("地面位图异常")
    floor = (
        np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8), count=N * N).reshape(N, N).astype(bool)
    )
    return p, now, usable, support, counts, floor


def replan(parts, *, old=False, study=False, edge=None, veto=None):
    from path6 import MID, RADIUS, Floor, field, nearest, occupancy

    p, now, usable, support, counts, floor = parts
    extra = np.zeros_like(counts)
    if study:
        from study65 import decide65, edge_columns

        allowed, info = decide65(now, support, p)
        if veto is not None:
            allowed[dense(veto, SHAPE[:2]).astype(bool)] = False
        if edge is not None:
            potential = dense(edge, counts.shape)
            if (potential > counts).any():
                raise ValueError("边缘点数量超界")
            extra = potential * edge_columns(potential, counts, floor, info["edge_enabled"])
    else:
        allowed, info = decide(now, support, p, only_a=old)
    removed = (usable * allowed).sum(axis=2)
    grid = counts - extra
    grid[MID : MID + SHAPE[0], MID - 4 : MID - 4 + SHAPE[1]] -= removed.astype(grid.dtype)
    if (grid < 0).any():
        raise ValueError("近场扣除计数异常")
    occ = occupancy(grid.astype(np.float32))
    nearest_m, xy = nearest(occ)
    f = Floor(None)
    f.valid = True
    f.d = field(occ)
    f.g = field(floor)
    return {
        "route": f.choose(0.0, 0.0)[0],
        "blocked": bool(f.d[MID, MID] < RADIUS + 0.04),
        "distance": nearest_m,
        "xy": xy,
        "removed": int(removed.sum() + extra.sum()),
        "edge_removed": int(extra.sum()),
        "profile": info["left_profile"],
    }


def replay_row(row, summary, is65=False):
    audit = row["path"].get("near_audit")
    if audit is None:
        return
    parts = decode(audit)
    before = replan(parts, old=True)
    standard = replan(parts)
    if is65 and ("edge65" not in audit or "veto65" not in audit):
        raise ValueError("R6.5 缺少边缘核对数据")
    trial = replan(
        parts,
        study=True,
        edge=audit.get("edge65") if is65 else None,
        veto=audit.get("veto65") if is65 else None,
    )
    summary["study_blocked"] += int(trial["blocked"])
    summary["trial_routes"][trial["route"]] += 1
    summary["edge_points"] += trial["edge_removed"]
    after = trial if is65 else standard
    actual = row["path"]["echo"]
    summary["frames"] += 1
    summary["old_blocked"] += int(before["blocked"])
    summary["new_blocked"] += int(standard["blocked"])
    summary["profiles"][after["profile"]] += 1
    summary["routes"][after["route"]] += 1
    if not (
        (
            not is65
            or (
                actual["r64_blocked"] == standard["blocked"]
                and actual["edge_removed"] == trial["edge_removed"]
            )
        )
        and actual["after_blocked"] == after["blocked"]
        and actual["removed"] == after["removed"]
        and actual["after_m"] == after["distance"]
        and actual["after_xy"] == after["xy"]
        and actual["left_profile"] == after["profile"]
        and (not 0 <= row["gap_ms"] <= 50 or row["follow6"]["route"] == after["route"])
    ):
        summary["mismatch"].append(row["seq"])


def new_summary():
    return {
        "frames": 0,
        "study_blocked": 0,
        "trial_routes": Counter(),
        "edge_points": 0,
        "old_blocked": 0,
        "new_blocked": 0,
        "mismatch": [],
        "routes": Counter(),
        "profiles": Counter(),
    }
