"""Select one rear strip per retreat. Only live hazards and localization can invalidate it."""

import numpy as np
from scipy.spatial import cKDTree
from grid50 import D
from proof57 import tail_coverage58, tail_extent58, tiny_other64
from tune63 import REVERSE_DISTANCE, REVERSE_PROBE, TARGET_CONF, reverse_reach
from scene55 import box_ok, finite

REAR = np.array([(x, y) for x in range(-13, -7) for y in range(-5, 6)])
OUTSIDE = (REAR[:, 0] < -8) | (abs(REAR[:, 1]) > 4)
BRAKE_ROWS = np.array([(x, y) for x in range(-tail_extent58(REVERSE_PROBE), -13)
                       for y in range(-5, 6)])


class Trail:
    def __init__(self):
        self.segment = None
        self.approved = None

    def approve(self, r, leg):
        """Remember a checked proposal. Only the SDK guard knows if it started."""
        if self.segment and self.segment[0][3] == leg:
            binding = self.segment[0]
            target = binding[1] if binding[1] is not None else r["identity"].get("prior_id")
            self.approved = binding, target

    def continuation(self, r, back, lost_escape):
        """Identity transitions cannot create a leg or change its segment owner."""
        if not (back and self.approved and self.segment and r.get("trail58")
                and r.get("back57") and not r.get("api_error")):
            return None
        binding, target = self.approved
        task, owner, epoch, seq = binding
        if (binding != self.segment[0] or type(target) is not int or target <= 0
                or (task, epoch, seq) != (r["task"], r["path"]["map47"]["epoch"], back.seq)
                or r["seq"] <= seq or not r["path"].get("registered")
                or r["identity"].get("prior_id") != target
                or r.get("target_id") not in (None, target)):
            return None
        state, why = r.get("state"), r["follow6"].get("why")
        if state == "TRACK":
            weak = (why == "WEAK_TARGET" and box_ok(r.get("box"))
                    and finite(r.get("conf")) and 0 <= r["conf"] < TARGET_CONF)
            if (r.get("target_id") != target or r.get("status") != "OK"
                    or r.get("identity_check") not in ("SINGLE", "DISTINCT")
                    or not (r["follow6"].get("valid") or weak)):
                return None
        elif state in ("LOST", "CONFIRM", "REBOUND"):
            if why != state or r.get("identity_check") != state:
                return None
        else:
            return None
        # Do not reinterpret another person, a crowd or an unresolved detection
        # as a brief loss of the original track.
        count = r.get("detector_count")
        candidates = r["identity"].get("candidates", [])
        if (not lost_escape and owner is None and state == "LOST" and r.get("target_id") is None
                and back.trigger == "LOST_FRONT_BLOCKED" and count == len(candidates) == 1
                and r["identity"].get("reason") in ("LOW_RECENT", "SHORT_BOX")
                and tiny_other64(candidates[0], target)
                and r.get("track_ids") == [candidates[0]["id"]]):
            return dict(owner=None, target=target, other64=candidates[0])
        if count not in (0, 1) or (count == 1 and r.get("track_ids") != [target]):
            return None
        if any(c.get("id") != target for c in r["identity"].get("candidates", [])):
            return None
        # A stopped guard cannot accept continuation-only packets. Require a
        # normal tracking or search start, retaining the same mapped endpoint.
        if (r.get("inactive_leg63") == seq and owner != r.get("target_id")
                and (lost_escape or (state == "TRACK" and r["follow6"].get("valid")))):
            owner = r.get("target_id")
            binding = task, owner, epoch, seq
            self.segment = binding, self.segment[1]
            self.approved = binding, target
        return dict(owner=owner, target=target)

    @staticmethod
    def coverage(m, audit):
        if isinstance(m, np.ndarray):
            from path6 import MID
            pts = np.argwhere(m[MID-13:MID+1, MID-10:MID+11]) - [13, 10]
            extra = np.argwhere(m[MID-15:MID-13, MID-6:MID+7]) - [15, 6]
        else:
            pts = np.asarray(m.get("rear", []), float).reshape(-1, 2)
            extra = m.get("rear_brake63", [])
        if not len(pts) or not np.isfinite(pts).all():
            audit["reason"] = "NO_MAP_SUPPORT"
            return False
        strip = REAR[OUTSIDE]
        options = (.22, .17, .12, .07)
        if len(extra):
            pts = np.vstack((pts, np.asarray(extra, float).reshape(-1, 2)))
            strip = np.vstack((strip, BRAKE_ROWS))
            options = (REVERSE_PROBE, *options)
        dist = cKDTree(pts).query(strip)[0] * D
        stance = int((~OUTSIDE).sum())
        audit.update(stance_cells=stance, queried_cells=len(strip)+stance, options58=[])
        for need in options:
            selected = strip[:, 0] >= -tail_extent58(need)
            holes = strip[selected & (dist > .075)].tolist()
            count = int(selected.sum()) + stance
            audit.update(required_m=need, covered=count-len(holes), checked_cells=count,
                         gap_m=float(dist[selected].max()), isolated58=holes)
            covered = tail_coverage58(audit)
            audit["options58"].append(dict(need=need, map=covered))
            if covered:
                return True
        audit["reason"] = "MAP_GAP"
        return False

    def check(self, r, s, back):
        m = r["path"]["map47"]
        direct = r.get("strips57", {}).get("rear", {})
        audit = r["rear58"] = dict(
            source="NONE", reason="DISABLED", direct=bool(direct.get("clear"))
        )

        def reject(reason):
            audit["reason"] = reason
            return False

        if not r.get("back57"):
            return False
        if not r.get("trail58") and direct.get("clear") is True:
            audit.update(source="DIRECT", reason="DIRECT")
            s.verified_tail58 = True
            return True
        if not r.get("trail58"):
            return reject("NO_DIRECT_REAR")
        pose = np.asarray(r["path"].get("odom30"), float)
        if (m.get("reset") or not r["path"].get("registered")
                or pose.shape != (3,) or not np.isfinite(pose).all()):
            return reject("POSE_RESET")
        if r.get("gap_ms") is None or not 0 <= r["gap_ms"] <= 50:
            return reject("STALE_PAIR")
        if back is None:
            self.segment = self.approved = None
            audit["coverage_query63"] = True
            if not self.coverage(s.history63, audit):
                return reject(audit["reason"])
            audit.update(coverage_seq63=r["seq"], locked63=False)
            need = audit["required_m"]
        else:
            segment = getattr(self, "segment", None)
            owner = getattr(s, "retreat_owner63", r.get("target_id"))
            binding = (r["task"], owner, m["epoch"], getattr(back, "seq", None))
            if not segment or binding != segment[0]:
                return reject("SEGMENT_CHANGED")
            audit.update(segment[1], locked63=True, queried_cells=0)
            dist = float((pose[:2] - back[0]) @ back[1])
            need = reverse_reach(back[2] - max(0., dist), audit["required_m"])

        # A map cell may not clear a current warning, confirmed wall or unconfirmed object in the strip.
        for k in ("weak", "drops", "occ"):
            for cell in s.live_grid62.get(k, []):
                if -15 <= cell[0] <= -7 and abs(cell[1]) <= 6:
                    return reject("REAR_" + k.upper())
        for group in r["path"]["evidence19"]["clusters"]:
            if any(-15 <= x <= -7 and abs(y) <= 6 for x, y in group["cells"]):
                return reject("REAR_CLUSTER")
        xy = s.relative(s.hits)
        if ((xy[:, 0] >= -0.75) & (xy[:, 0] <= -0.35) & (abs(xy[:, 1]) <= 0.29)).any():
            return reject("MAP_OCCUPIED")
        if (
            direct.get("raw_ok58") is not True
            or direct.get("stamp58") != r["path"]["scan_ns"]
        ):
            return reject(
                "SCAN_UNVERIFIED" if "raw_ok58" not in direct else "REAR_RETURN"
            )
        audit.update(
            source="ONLINE_MAP",
            reason="SUPPORTED",
            epoch=m["epoch"],
            seq=r["seq"],
            task=r["task"],
            stamp=r["path"]["scan_ns"],
            raw_ok=True,
        )
        # Restricted to this cycle's reverse checks. Never rewrite the main costmap.
        s.trail58 = True
        s.probe58 = need
        s.verified_tail58 = True
        s.trail_limit58 = min(REVERSE_DISTANCE, round(audit["required_m"] - 0.02, 6))
        audit["limit_m"] = s.trail_limit58
        if back is None:
            owner = getattr(s, "retreat_owner63", r.get("target_id"))
            binding = (r["task"], owner, m["epoch"], r["seq"])
            self.segment = (binding, {k: audit[k] for k in (
                "coverage_seq63", "required_m", "isolated58", "gap_m",
                "covered", "checked_cells", "stance_cells")})
        return True
