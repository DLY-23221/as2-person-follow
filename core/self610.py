"""Stationary AS2 preview only. Confirm repeatable guard returns in robot XYZ.
Reference observations are independent of the R6.9 report. Unknown or
incomplete samples cannot release a density veto.
"""

from functools import lru_cache
from hashlib import sha256
from itertools import product
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from audit63 import dense
from study65 import SHAPE, density_veto, _keys, PEAKS

OFFSETS = np.array(list(product(range(-1, 2), repeat=3)))
# Count per 5 mm voxel. Keep the previous 16-point trigger for recording
# and for unknown positions. Only an independently matched guard may use the preview limit.
HEAD_PEAK_LIMIT = 25  # R6.10 baseline
PREVIEW_PEAK_LIMIT = 30  # R6.11 only


@lru_cache(maxsize=1)
def reference():
    raw = Path(__file__).with_name("self610.json").read_bytes()
    if sha256(raw).hexdigest() != "c49279efbef5f5a308ac443c221e79898d6a33af11897e82101d873d83892a34":
        raise ValueError("机头三维参考校验失败")
    ref = json.loads(raw)
    known = np.asarray(ref["support"])
    allowed = np.zeros((26, 42, 110), bool)
    keys = (known[:, None] + OFFSETS[None]).reshape(-1, 3) - [68, -21, -62]
    keys = keys[((keys >= 0) & (keys < allowed.shape)).all(1)]
    allowed[tuple(keys.T)] = True
    return {(x, y, z): np.array(c) for x, y, z, c in ref["keys"]}, allowed


def shape_match(k, v, limit=HEAD_PEAK_LIMIT, spread=False):
    if v[13] > limit:
        return False
    bank = reference()[0].get(tuple(k))
    if bank is None:
        return False
    total = v.sum()
    mass = bank.sum(1)
    high = mass.max()
    if total > high:
        # Sparse reference snapshots underestimate the upper tail. Retain
        # the original veto except for high-overlap, well-sampled shapes.
        if not spread or len(mass) < 30 or total > min(high * 1.05, mass.mean() + 3 * mass.std()):
            return False
    if total < max(25, mass.min()) or v[13] > 0.35 * total:
        return False
    # A new occupied 5 mm voxel cannot be evidence for a known shape.
    if (v[bank.max(0) == 0] > 0).any():
        return False
    similarity = np.minimum(v / total, bank / np.maximum(1, mass[:, None])).sum(1)
    if total > high:
        return bool(similarity.max() >= 0.85 and (similarity >= 0.70).sum() >= 10)
    return bool(similarity.max() >= 0.75 and (similarity >= 0.70).sum() >= 3)


def inspect(xyz, peak, limit=HEAD_PEAK_LIMIT, spread=False):
    if not np.any(peak[7:9, 3:6] > 16):
        return []
    x, y, z = xyz.T
    pts = xyz[(x > 0.36) & (x < 0.45) & (np.abs(y) < 0.08)]
    if len(pts) < 17:
        return []
    unique, first, counts = np.unique(_keys(pts), return_index=True, return_counts=True)
    hist = dict(zip(unique, counts))
    records = []
    for i, j in np.argwhere((peak > 16) & (peak <= limit)):
        if i not in (7, 8) or not 3 <= j <= 5:
            continue
        # Refuse to classify a whole column if multiple unexplained clusters
        # coincide. This test uses the same 5 mm keys as the original veto.
        groups = []
        for ix in np.flatnonzero(counts >= 4):
            x, y, z = pts[first[ix]]
            if int(np.rint(x / 0.05)) != i or int(np.rint(y / 0.05)) + 4 != j:
                continue
            if z < -0.05 or counts[ix] >= max(10, 2 * PEAKS.get(unique[ix], 0) + 5):
                groups.append(ix)
        if len(groups) != 1:
            continue
        ix = groups[0]
        if counts[ix] != peak[i, j]:
            continue
        k = np.rint(pts[first[ix]] / 0.005).astype(int)
        templates, allowed = reference()
        if tuple(k) not in templates:
            continue
        # Keep the veto if another point in the same 5 cm column lies
        # outside the repeated 3-D support plus one neighbouring bin.
        col = (np.rint(pts[:, 0] / 0.05) == i) & (np.rint(pts[:, 1] / 0.05) == j - 4)
        q = np.rint(pts[col] / 0.005).astype(int) - [68, -21, -62]
        if not len(q) or (q < 0).any() or (q >= allowed.shape).any() or not allowed[tuple(q.T)].all():
            continue
        v = np.array([hist.get(key, 0) for key in _keys((k + OFFSETS) * 0.005)])
        if shape_match(k, v, limit, spread):
            records.append([int(i), int(j) - 4, k.tolist(), v.tolist()])
    return records


def live(xyz, audit):
    peak = dense(audit["detail69"]["peak"], SHAPE[:2])
    audit["known_head_peak_limit610"] = HEAD_PEAK_LIMIT
    audit["known_head_peak_limit611"] = PREVIEW_PEAK_LIMIT
    audit["self610"] = inspect(xyz, peak, PREVIEW_PEAK_LIMIT, spread=True)


def recover(archive, rows, limit=HEAD_PEAK_LIMIT, spread=False):
    """Use exact unpickled numeric samples only when the saved peak map agrees."""
    found = 0
    for r in rows:
        a = r["path"]["near_audit"]
        if "self610" in a or "detail69" not in a:
            continue
        peak = dense(a["detail69"]["peak"], SHAPE[:2])
        if not np.any(peak[7:9, 3:6] > 16):
            continue
        name = f"images/{r['seq']:06d}_points.npz"
        if name not in archive.namelist() or found >= 20 or archive.getinfo(name).file_size > 12_000_000:
            continue
        src = io.BytesIO(archive.read(name))
        with ZipFile(src) as inner:
            if sum(q.file_size for q in inner.infolist()) > 32_000_000:
                continue
        src.seek(0)
        with np.load(src, allow_pickle=False) as d:
            xyz, height = d["xyz"], d["height"]
            if (
                xyz.shape != (height.size, 3)
                or height.ndim != 1
                or height.size > 250000
                or not np.isfinite(xyz).all()
                or not np.isfinite(height).all()
            ):
                continue
            xyz = xyz[(height >= 0.075) & (height <= 0.84)]
            measured = np.zeros_like(peak)
            density_veto(xyz, peak=measured)
            if not np.array_equal(measured[7:9, 3:6], peak[7:9, 3:6]):
                continue
            a["self610"] = inspect(xyz, peak, limit, spread)
            found += 1
    return found


def matched(a, peak, limit=HEAD_PEAK_LIMIT, spread=False):
    result = np.zeros_like(peak, bool)
    for i, j, k, data in a.get("self610", []):
        v = np.asarray(data)
        if i not in (7, 8) or j not in (-1, 0, 1) or len(k) != 3:
            continue
        if v.shape != (27,) or v.dtype.kind not in "iu" or (v < 0).any() or (v > 250000).any():
            continue
        if v[13] != peak[i, j + 4] or not 16 < v[13] <= limit:
            continue
        if shape_match(k, v, limit, spread):
            result[i, j + 4] = True
    return result
