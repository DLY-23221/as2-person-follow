"""Independent checks for head geometry and odometry continuity."""

from types import SimpleNamespace
import numpy as np

from core16 import ANCHOR_MIN45, MATCH_MIN45, head_anchor
from ground21 import pose_of
from path6 import TL32
from returns14 import fixed_height, regions


def shell(xyz):
    # Same sensor distances as RecordedBank.head_rays, in metres.
    radius = np.linalg.norm(xyz - TL32, axis=1)
    return (radius >= .085) & (radius <= .135)


def bins(xyz):
    # One centimetre cells in a < 30 cm region. Count a ray cluster only once.
    return np.floor(xyz * 100).astype(np.int32) @ np.array([10000, 100, 1])


class HeadCheck:
    """Only the two shipped empty-scene templates define the reference."""
    def __init__(self, bank):
        groups = []
        for tree in bank.trees:
            xyz = tree.data[:, :3] * .018
            region = head_anchor(xyz, fixed_height(xyz), regions(xyz)[0])
            keys, counts = np.unique(bins(xyz[region & shell(xyz)]), return_counts=True)
            groups.append(keys[counts >= 6])
        self.expected = np.intersect1d(*groups)

    def __call__(self, raw, anchor, matched, note):
        # 'matched' is the existing per-point XYZ + ray match to BOTH banks.
        # Additional returns farther out are not a vote against the head.
        ids = np.flatnonzero(anchor)
        ids = ids[shell(raw[ids])]
        good = ids[matched[ids]]
        fraction = len(good) / max(1, len(ids))
        covered = np.intersect1d(self.expected, bins(raw[good])).size
        coverage = covered / max(1, len(self.expected))
        ok = (len(good) >= ANCHOR_MIN45 and fraction >= MATCH_MIN45
              and coverage >= MATCH_MIN45)
        note["anchor_review63"] = dict(points=len(ids), matched=len(good), ratio=fraction,
                                       cells=int(covered), expected=len(self.expected),
                                       coverage=coverage, accepted=bool(ok))
        if ok:
            note["anchor_raw_failed63"] = note["anchor_failed45"]
            note.update(registered=True, anchor_failed45=[])
        return ok


def hold_pose(ground, state, imu_error, seq, t, stamp):
    """Validate pose continuity without publishing a scan or observing any floor."""
    tracker = ground.online
    if (not tracker or not tracker.pose_only or not state or state.get("mode") != 3
            or state.get("error", 1) or not 0 <= imu_error <= .035
            or not abs(state["pitch"]) < .20 or not abs(state["roll"]) < .20):
        return None
    pose = np.asarray(pose_of(state), float)
    twist = [*state["velocity"][:2], state["gyro"]]
    if not np.isfinite([*pose, *twist, state["t"]]).all():
        return None
    diag = dict(scan_ns=int(stamp), state_t=state["t"], odom30=pose.tolist())
    if tracker.update(SimpleNamespace(twist=twist, diag=diag), pose, t, seq) is None:
        return None
    return diag
