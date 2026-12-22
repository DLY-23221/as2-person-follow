"""AS2 preview: distinguish a visible target from a trusted current 3-D fix."""

from types import SimpleNamespace

import numpy as np
from semantic67 import AutoLock
from relink54 import find_candidate, Votes
from resume55 import isolated, Fresh
from depth43 import estimate, Continuity
from bearing44 import aim
from track46 import VisualMemory
from person6 import Target as Prior, observation as base_observation, sample40
from tune63 import TARGET_CONF, RECOVER_COS
from visual53 import Chain, HOLD, separate
from recover63 import Recovery63


def observation(row, short=False):
    return base_observation(row, short, min_conf=TARGET_CONF)


class Lock53(AutoLock):
    link53 = None
    pending54 = False

    def use_recent_reference(self):
        # The inherited tracker, continuity checks and multi-person review
        # share two reference slots. Give them the same trusted rolling
        # feature, so no path can rank or veto using the first pose.
        if self.recent is not None:
            self.anchor = self.recent

    def _follow(self, people, t):
        self.use_recent_reference()
        if self.pending54:
            self.status = "REVIEW"
            self.score = self.candidate = None
            self.hits = 0
            self.link40 = None
            return None
        m = self.link53
        if m is None:
            return super()._follow(people, t)
        same = [p for p in people if p.tid == self.tid and p.mask is not None]
        if len(same) != 1:
            return super()._follow(people, t)
        p = same[0]
        # A visibly cropped detection must not overwrite the full-body gallery.
        if not m["partial"]:
            if self.status in HOLD:
                # Strong full-body return to the continuously visible track.
                score = lambda q: float(q.feat @ self.recent)
                if (
                    score(p) >= self.cfg["recover_min_cos"]
                    and all(
                        score(p) - score(q) >= self.cfg["recover_margin"]
                        for q in people
                        if q is not p
                    )
                ):
                    self.score = score(p)
                    return self._accept(p, t, "TRACK")
            old = (self.tid, self.last_seen, self.recent)
            v = super()._follow(people, t)
            if v is p:
                return v
            self.tid, self.last_seen, self.recent = old
        self.status = "PARTIAL" if m["partial"] else "REVIEW"
        self.candidate = self.score = None
        self.hits = 0
        return p


def upper(frame, box, mask, rows=None):
    x, y, u, v = map(int, box)
    h = min(v - y, rows if rows is not None else (v - y) // 2)
    patch = frame[y : y + h, x:u].copy()
    patch[~mask[y : y + h, x:u].astype(bool)] = 0
    return patch


def similarity(encoder, a, b):
    # Compare the same fraction from the top at the current apparent scale.
    h = min(len(a), round(len(b) * a.shape[1] / b.shape[1]))
    j = min(len(b), round(h * b.shape[1] / a.shape[1]))
    if min(h, j) < 1 or not a[:h].any() or not b[:j].any():
        return None
    s = float(encoder(a[:h]) @ encoder(b[:j]))
    return s if np.isfinite(s) else None


def collapse_duplicates(lock, vision, people):
    """Fold boxes of the same person into one track before ReID runs.

    Two detections are the same person when their boxes overlap by IoU > 0.5
    and their ReID embeddings are near-identical (cosine >= 0.80).  Only a full
    collapse to a single survivor changes the scene, so genuine multi-person
    frames keep the normal DISTINCT/TARGET_OVERLAP review path untouched.
    """
    if not people:
        return people, None
    if len(people) == 1:
        review = getattr(vision, "overlap_review", None)
        if review and review.get("duplicate_like"):
            return people, dict(
                kept=int(people[0].tid), dropped=[], raw_count=review.get("count", 1)
            )
        return people, None
    from identity43 import overlap

    n = len(people)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = people[i], people[j]
            if overlap(a.box, b.box) > 0.5 and float(a.feat @ b.feat) >= 0.80:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    if len(groups) != 1:
        return people, None
    lock_tid = getattr(lock, "tid", None)
    members = [people[i] for i in next(iter(groups.values()))]
    chosen = next((p for p in members if p.tid == lock_tid), None)
    if chosen is None:
        chosen = max(
            members,
            key=lambda p: (
                float(p.confidence),
                (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]),
            ),
        )
    dropped = [int(p.tid) for p in members if p is not chosen]
    return [chosen], dict(kept=int(chosen.tid), dropped=dropped)


class Target(Prior):
    review_wide = True
    min_target_conf = TARGET_CONF

    def __init__(self, cfg, command, client=None, *, preview=False, qwen_recover=True):
        self.qwen_recover = qwen_recover
        self.upper_min63 = cfg["target"]["recover_min_cos"]
        options = dict(cfg, perception=dict(cfg["perception"], eligible_conf=TARGET_CONF),
                       target=dict(cfg["target"], recover_min_cos=RECOVER_COS))
        self.lock = Lock53(options, command, client)
        self.clear(command)

    def clear(self, command):
        super().clear(command)
        self.recovery63 = Recovery63()
        self.chain = Chain()
        self.patch = None
        self.trusted = None
        self.lock.link53 = None
        self.lock.pending54 = False
        self.reference54 = None
        self.full57 = None
        self.series57 = Votes()
        self.motion57 = []
        self.auto57 = self.next_view57 = False
        self.check57 = None
        self.single_retry57 = False
        self.fresh = Fresh()
        self.relinked54 = False
        self.votes = Votes()

    def refresh57(self, r, people, count):
        lock = self.lock
        new_view = self.next_view57
        self.next_view57 = False
        if not self.auto57 or lock.anchor is not None or lock.pending is not None:
            self.check57 = None
            return
        if new_view:
            self.single_retry57 = False
        if lock.status == "AMBIGUOUS" and len(people) == count and count in (0, 1):
            # Wait while ambiguous. No direct assignment, even with one remaining ID.
            key = (r["task"], tuple(int(x.tid) for x in people))
            old = self.check57
            n = old[2] + 1 if old and old[:2] == (key, r["seq"] - 1) else 1
            self.check57 = (key, r["seq"], n)
            if n >= 3 and (not count or not self.single_retry57):
                self.check57 = None
                self.single_retry57 = bool(count)
                lock.reset(lock.command)
                r["ambiguity57"] = "REQUERY" if count else "SCAN_AGAIN"
            return
        self.check57 = None
        if new_view and lock.status in ("NO_MATCH", "RESELECT"):
            lock.reset(lock.command)

    def update(self, r, frame, vision, people, xyz, t):
        from identity43 import measures

        lock = self.lock
        people, merged = collapse_duplicates(lock, vision, people)
        view = vision
        if merged is not None:
            view = SimpleNamespace(
                n_detected=len(people),
                overlap_review=None,
                scene_features=None,
                scene_masks39=(),
            )
            r["duplicate_merged"] = merged
        self.refresh57(r, people, view.n_detected)
        # Compute pre-selection diagnostics and rival scores against the
        # same reference that Lock53 will use for this frame.
        lock.use_recent_reference()
        r["identity"] = {"candidates": [measures(lock, p) for p in people]}
        r["detector_count"] = view.n_detected
        if view.n_detected == 1 and not people and getattr(view, "single_raw64", None):
            r["single_raw64"] = view.single_raw64
        if view.overlap_review is not None:
            r["overlap_review"] = view.overlap_review
        candidate = None
        if (
            self.reference54
            and self.patch is not None
            and self.trusted == (r["task"], lock.tid)
            and lock.status
            in ("TRACK", "REVIEW", "PARTIAL", "LOST", "UNCERTAIN", "CONFIRM", "REBOUND")
            and len(set(q.tid for q in people)) == len(people)
            and all(
                np.isfinite(q.feat).all() and np.isfinite(q.confidence) for q in people
            )
        ):
            candidate = find_candidate(r, lock.tid, self.reference54[0])
        lock.pending54 = bool(candidate)
        m = self.chain.sample(r, lock.tid)
        if (
            not candidate
            and self.relinked54
            and self.reference54
            and self.trusted == (r["task"], lock.tid)
            and self.chain.key == self.trusted
            and self.ranges.last is not None
            and lock.status in ("TRACK", "REVIEW", "PARTIAL", "REBOUND")
            and m is None
        ):
            # A skipped scan or a long depth gap requires a new series, not a carried command.
            from visual53 import shorter, top_overlap

            items = [
                q
                for q in r["identity"]["candidates"]
                if q["id"] == lock.tid and q["gate"] == "ELIGIBLE"
            ]
            if len(items) == 1:
                b = items[0]["box"]
                ref = self.reference54[0]
                if shorter(ref, b) and top_overlap(ref, b) >= 0.65:
                    candidate = dict(
                        old=lock.tid,
                        candidate=lock.tid,
                        top_iou=round(top_overlap(ref, b), 4),
                        isolated=separate(r, lock.tid, b),
                        resample=True,
                    )
                    lock.pending54 = True
        lock.link53 = m
        previous = self.ranges.last
        try:
            p = super().update(r, frame, view, people, xyz, t)
        finally:
            lock.link53 = None
            lock.pending54 = False
        note = r["identity"]
        note["reference63"] = "RECENT"
        if note["reason"] in ("LOW_ANCHOR", "LOW_COMBINED", "LOW_RECOVERY_SCORE"):
            note["reason"] = "LOW_RECENT"
        if r.get("identity_check") == "TARGET_OVERLAP" and p is not None:
            from edge60 import resolve_small, measure_duplicate_masks
            measure_duplicate_masks(r, getattr(view, "scene_masks39", ()))
            if resolve_small(r):
                # Preserve continuity for the next frame, without updating the gallery.
                self.last40 = sample40(r["task"], r["seq"], t, int(p.tid), r["box"])
        if not (m and p is not None and r["state"] in HOLD):
            self.fresh = Fresh()
        if candidate and p is None:
            self.recovery63.discard()
            return self.relink(r, frame, vision, people, xyz, t, candidate)
        self.votes = Votes()
        if m and p is not None and r["state"] in HOLD:
            r["visual53"] = dict(m, source="MASK_NOW")
            self.check(r, p, frame, vision, previous, t, {q.tid: q for q in people})
        elif (
            p is not None
            and r["state"] == "TRACK"
            and r["status"] == "OK"
            and r["identity_check"] in ("SINGLE", "DISTINCT")
        ):
            if observation(r, True) == "OK":
                if self.auto57 and self.qwen_recover:
                    self.recovery63.remember(r, frame, p, t)
                self.relinked54 = False
                self.patch = upper(frame, r["box"], p.mask)
                self.trusted = (r["task"], p.tid)
                self.reference54 = (r["box"].copy(), (r["x_m"], r["y_m"]))
                self.full57 = (
                    r["task"],
                    p.tid,
                    t,
                    r["box"].copy(),
                    np.array([r["x_m"], r["y_m"]]),
                )
                self.motion57 = (self.motion57 + [self.full57])[-8:]
                self.series57 = Votes()
        elif p is None or self.trusted != (r["task"], p.tid):
            self.patch = self.trusted = self.reference54 = None
        if p is None and self.full57 and r["state"] in ("LOST", "CONFIRM"):
            p = self.full_return57(r, people, xyz, t)
        if self.auto57 and self.qwen_recover:
            if p is None and r["state"] in ("LOST", "UNCERTAIN", "CONFIRM"):
                q = self.recovery63.select(r, frame, people, lock, t)
                if q is not None and xyz is not None:
                    b = list(map(int, q.box))
                    depth = self.return_depth63(xyz, q, b)
                    if depth is not None:
                        # Seed from this live mask only after snapshot and depth review.
                        lock._new(q, t)
                        p = self.rebound63(r, q, b, depth, t, "QWEN_RETURN63")
                        r["qwen_recover63"]["result"] = "REBOUND"
                        self.recovery63 = Recovery63()
            elif self.recovery63.pending is not None:
                # A local return always wins over an older asynchronous choice.
                self.recovery63.discard()
        self.chain.remember(r)
        return p

    @staticmethod
    def return_depth63(xyz, p, b):
        from bearing44 import compare, MAX_ERROR
        depth = estimate(xyz, p.mask)[0]
        if (depth["status"] != "OK" or depth.get("support", 0) < 25
                or not 0 <= depth.get("xy_disagreement_m", 1) <= .15
                or not np.isfinite([depth["x_m"], depth["y_m"]]).all()):
            return
        angles = compare(dict(depth, box=b, aim44=aim(b, p.mask)))
        if angles and abs(angles["delta_deg"]) <= MAX_ERROR:
            return depth

    def full_return57(self, r, people, xyz, t):
        # Never use the previous measured distance to move. This branch only
        # supplies identity votes, and returns a zero-motion REBOUND frame.
        from recovery57 import plausible

        old = self.full57
        lock = self.lock
        dt = t - old[2]
        if old[:2] != (r["task"], lock.tid) or not 0 < dt <= 4.0 or xyz is None:
            return
        cand = plausible(r, old[3], lock.cfg)
        if not cand:
            return
        note = r["full57"] = dict(candidate=cand["id"], result="RECHECK")
        p = next(q for q in people if q.tid == cand["id"])
        b = cand["box"]
        if not separate(r, p.tid, b):
            return
        depth = self.return_depth63(xyz, p, b)
        if depth is None:
            return
        xy = np.array([depth["x_m"], depth["y_m"]])
        # Short visual track trend is only an association hint in body coordinates.
        pred = old[4]
        prev = [
            v
            for v in self.motion57
            if v[:2] == old[:2] and 0.2 <= old[2] - v[2] <= 0.65
        ]
        if prev:
            slope = np.median([(old[4] - v[4]) / (old[2] - v[2]) for v in prev], axis=0)
            pred = pred + slope * min(dt, 0.35) / max(1.0, np.linalg.norm(slope) / 1.8)
        err = min(np.linalg.norm(xy - pred), np.linalg.norm(xy - old[4]))
        note.update(xy=xy.tolist(), error_m=round(float(err), 4))
        if err > min(0.85, 0.22 + dt * 1.4):
            return
        hits = self.series57.accept((r["task"], old[1], p.tid), r["seq"], t, xy)
        note.update(hits=hits, result="VOTING")
        if hits < lock.cfg["recover_frames"]:
            return
        note["result"] = "REBOUND"
        return self.rebound63(r, p, b, depth, t, "FULL_RETURN57")

    def rebound63(self, r, p, b, depth, t, reason):
        lock = self.lock
        lock.score = None
        lock._accept(p, t, "REBOUND")
        self.ranges = Continuity()
        self.ranges.update(depth, t)
        self.memory46 = VisualMemory()
        self.previous37 = self.last40 = self.pending41 = self.full57 = None
        self.motion57 = []
        self.chain = Chain()
        self.series57 = Votes()
        r.update(
            state="REBOUND",
            identity_check="REBOUND",
            target_id=p.tid,
            box=b,
            conf=float(p.confidence),
            status="RECHECK_NEXT_SCAN",
        )
        r["identity"]["reason"] = reason
        return p

    def relink(self, r, frame, vision, people, xyz, t, m):
        r["relink54"] = m
        lock = self.lock
        tid = m["candidate"]

        def wait(reason, reset=True):
            if reset:
                self.votes = Votes()
            m.update(result=reason, hits=self.votes.count)
            r.update(state="REVIEW", identity_check="REVIEW", status="NO_CURRENT_FIX")
            r["identity"]["reason"] = "NEW_ID_RECHECK"
            return None

        if not m["isolated"]:
            return wait("BOX_CONFLICT")
        person = next(p for p in people if p.tid == tid)
        box = list(map(int, person.box))
        q = upper(frame, box, person.mask, rows=box[3] - box[1])
        score = m["upper_cos"] = similarity(vision.encoder, self.patch, q)
        if score is None or score < self.upper_min63:
            return wait("UPPER_WEAK")
        for other in people:
            if other.tid == tid:
                continue
            if not any(
                c["id"] == other.tid and c["gate"] == "ELIGIBLE"
                for c in r["identity"]["candidates"]
            ):
                continue
            alt = similarity(
                vision.encoder, self.patch, upper(frame, other.box, other.mask)
            )
            if alt is None or score - alt < lock.cfg["recover_margin"]:
                return wait("RIVAL")
        if xyz is None:
            return wait("NO_SCAN")
        depth = estimate(xyz, person.mask)[0]
        m.update(
            measured_m=depth.get("range_m"),
            depth_status=depth["status"],
            support=depth.get("support"),
        )
        if depth["status"] != "OK":
            return wait("UNRELIABLE_DEPTH")
        xy = depth["x_m"], depth["y_m"]
        # Only reconnect the specific in-place split. No stale depth goes to navigation.
        if (
            not np.isfinite(xy).all()
            or np.linalg.norm(np.subtract(xy, self.reference54[1])) > 0.22
        ):
            return wait("DISTANCE_CHANGED")
        # Review candidate-local ranging independently of the original target record.
        # Do not mark the new ID accepted here. The commit frame is REBOUND (zero output).
        from bearing44 import compare, MAX_ERROR

        angles = compare(dict(depth, box=box, aim44=aim(box, person.mask)))
        if (
            person.confidence < TARGET_CONF
            or depth.get("support", 0) < 25
            or not angles
            or abs(angles["delta_deg"]) > MAX_ERROR
            or depth.get("xy_disagreement_m", 1) > 0.20
            or box[3] - box[1] < 105
            or box[0] < 3
            or box[2] > 1917
        ):
            return wait("RANGE_RECHECK")
        m["hits"] = self.votes.accept((r["task"], lock.tid, tid), r["seq"], t, xy)
        if m["hits"] < lock.cfg["recover_frames"]:
            return wait("CONFIRMING", False)
        lock.score = None
        lock._accept(person, t, "REBOUND")
        self.previous37 = self.pending41 = self.last40 = None
        self.memory46 = VisualMemory()
        self.ranges = Continuity()
        self.ranges.update(depth, t)
        self.votes = Votes()
        self.trusted = (r["task"], tid)
        self.relinked54 = True
        r.update(
            target_id=tid,
            state="REBOUND",
            identity_check="REBOUND",
            box=box,
            conf=round(float(person.confidence), 4),
            status="RECHECK_NEXT_SCAN",
        )
        r["identity"]["reason"] = "RELINK_UPPER_DEPTH"
        m["result"] = "REBOUND"
        self.chain.remember(r)
        self.chain.ref = self.reference54[0]
        return person

    def check(self, r, p, frame, vision, previous, t, others):
        lock = self.lock
        m = r["visual53"]
        m["depth_status"] = r["status"]
        m["current_support"] = r.get("support")
        m["measured_m"] = r.get("range_m")
        m["projection_m"] = {
            k: r[k].get("range_m") for k in ("CAD_Z90", "X_TEST") if k in r
        }

        def hold(why):
            if why != "DEPTH_REBUILD":
                self.fresh = Fresh()
            self.ranges.last = previous
            m["result"] = why
            r["identity"]["reason"] = "VISIBLE_RECHECK"
            for k in ("range_m", "x_m", "y_m", "support", "bearing_deg"):
                r.pop(k, None)
            if r["status"] == "OK":
                r["status"] = "NO_CURRENT_FIX"
            if why in ("BOX_CONFLICT", "RIVAL", "FULL_REVIEW"):
                lock.status = r["state"] = r["identity_check"] = "REVIEW"

        if not m["partial"]:
            return hold("FULL_REVIEW")
        if not isolated(r, p.tid, r["box"], lock.detect["eligible_conf"]):
            return hold("BOX_CONFLICT")
        if self.patch is None or self.trusted != (r["task"], p.tid):
            return hold("NO_REFERENCE")
        q = upper(frame, r["box"], p.mask, rows=r["box"][3] - r["box"][1])
        score = similarity(vision.encoder, self.patch, q)
        m["upper_cos"] = score
        if score is None or score < self.upper_min63:
            return hold("PARTIAL_APPEARANCE")
        # Compare like with like for other tracked people.
        for c in r["identity"]["candidates"]:
            if c["id"] == p.tid or c["gate"] != "ELIGIBLE":
                continue
            other = others.get(c["id"])
            if other is None:
                return hold("RIVAL")
            alt = similarity(
                vision.encoder, self.patch, upper(frame, c["box"], other.mask)
            )
            if alt is None or score - alt < lock.cfg["recover_margin"]:
                return hold("RIVAL")
        if r["status"] != "OK" or not previous:
            return hold("DEPTH_RECHECK")
        why = "SINGLE" if r["detector_count"] == 1 else "DISTINCT"
        probe = dict(
            r,
            state="TRACK",
            identity_check=why,
            identity=dict(r["identity"], reason="ACCEPTED"),
        )
        result = observation(probe, True)
        if result != "OK":
            return hold(result)
        res = self.fresh.check(r, t, previous, lock.cfg["recover_frames"])
        r["resume55"]["result"] = res
        if res not in ("OK", "DEPTH_RESTORED"):
            return hold(res)
        r.update(state="TRACK", identity_check=why, bearing44=probe["bearing44"])
        r["identity"]["reason"] = "ACCEPTED"
        lock.status = "TRACK"
        lock.last_seen = t
        self.last40 = sample40(r["task"], r["seq"], t, p.tid, r["box"])
        m["result"] = "UPPER_AND_DEPTH"
