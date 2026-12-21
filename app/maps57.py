"""Build a single planning snapshot from the environment map and aligned archive."""

from pathlib import Path
import numpy as np
import math, cv2, zipfile, hashlib, time
from place47 import image_points
from scipy.spatial import cKDTree
from place47 import Place, valid, features, unpack, similar, rot, CELL
from grid50 import D, inside, distances


def match60(fixed, live, record):
    """No shared odom origin assumed. Reject ambiguous/low-structure matches."""
    if min(len(fixed), len(live)) < 36:
        record.update(reason="TOO_FEW_FEATURES")
        return None
    if min(np.linalg.eigvalsh(np.cov(live.T))) < 9:
        record.update(reason="LINEAR_GEOMETRY")
        return None
    dst, lo = image_points(fixed)
    pad = 60
    dst = np.pad(dst, pad)
    dst = cv2.GaussianBlur(dst, (5, 5), 0.85)
    options = []
    center = live.mean(axis=0)
    for deg in range(-180, 180, 5):
        a = math.radians(deg)
        q = (live - center) @ rot(a).T
        tmp, l = image_points(q)
        if max(tmp.shape) > 110:
            continue
        tmp = cv2.GaussianBlur(np.pad(tmp, 2), (5, 5), 0.85)
        scores = cv2.matchTemplate(dst, tmp, cv2.TM_CCORR_NORMED)
        for _ in range(2):
            _, value, _, (j, i) = cv2.minMaxLoc(scores)
            origin = (np.array([i, j]) + lo - pad - l + 2) * 2
            options.append((value, a, origin))
            scores[max(0, i - 5) : i + 6, max(0, j - 5) : j + 6] = 0
    if not options:
        record.update(reason="EXTENT")
        return None
    tree = cKDTree(fixed)
    results = []
    for quality, yaw, origin in sorted(options, key=lambda p: -p[0])[:24]:
        if quality < 0.36:
            continue
        shift = origin - center @ rot(yaw).T
        for _ in range(8):
            x = live @ rot(yaw).T + shift
            dist, idx = tree.query(x)
            ok = dist <= 3.0
            if ok.sum() < 30:
                break
            a = live[ok].astype(float)
            b = fixed[idx[ok]].astype(float)
            u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
            if np.linalg.det(u @ vt) < 0:
                u[:, -1] *= -1
            mat = u @ vt
            yaw = math.atan2(mat[0, 1], mat[0, 0])
            shift = b.mean(0) - a.mean(0) @ mat
        dist, idx = tree.query(live @ rot(yaw).T + shift)
        ok = dist <= 1.7
        if ok.mean() < 0.70 or len(np.unique(idx[ok])) < 0.50 * len(live):
            continue
        score = float(np.exp(-0.5 * dist**2).mean())
        results.append((score, np.array([*shift, yaw])))
    results.sort(key=lambda p: -p[0])
    record.update(
        correlation=round(float(max(u[0] for u in options)), 4),
        poses=len(results),
        score=round(results[0][0], 5) if results else 0.0,
    )
    if not results or results[0][0] < 0.60:
        record.update(reason="LOW_SCORE")
        return None
    score, tf = results[0]
    if any(score - s < 0.08 and not similar(tf, f) for s, f in results[1:]):
        record.update(reason="AMBIGUOUS_POSE")
        return None
    record.update(reason="MATCH")
    return tf


def winner60(matches):
    # Retain the same separation threshold used to disambiguate poses.
    rank = sorted(matches, key=lambda v: -v[3])
    if not rank or (len(rank) > 1 and rank[0][3] - rank[1][3] < 0.08):
        return None
    return rank[0][:3]


class Catalogue(Place):
    def __init__(self, base, name, run):
        self.base57 = Path(base)
        self.explicit = name
        self.run57 = run
        self.published = None
        self.source = None
        self.hyp = None
        self.trials = 0
        self.audit60 = []
        self.last60 = {}
        self.cache60 = {}
        self.next_catalogue63 = 0.
        self.deferred63 = 0
        super().__init__(self.base57 / "as2_shared", name or run, run)

    def candidates(self):
        roots = [
            self.base57 / "as2_shared",
            self.base57 / "as2",
            *sorted(self.base57.glob("as2_nav*")),
            *sorted(self.base57.glob("as2_shadow*")),
        ]
        seen = set()
        for base in roots:
            for path in sorted(base.glob("*/current.npz")):
                k = path.parent.name
                if not valid(k) or k in seen or (self.explicit and k != self.explicit):
                    continue
                seen.add(k)
                yield path

    def add(self, g):
        info = g.diag.get("map47")
        if not info:
            return
        if self.epoch != info["epoch"]:
            self.hyp = self.published = self.source = None
            self.last60 = {}
            if self.epoch is not None:
                self.finish()
                self.folder = self.base57 / "as2_shared" / (self.explicit or self.run57)
                self.name = self.folder.name
                self.folder.mkdir(parents=True, exist_ok=True)
                self.base = self.folder / "current.npz"
                self.load_prior()
            self.tf = None
        # Route named and automatic registration through the same matcher.
        old = self.old
        try:
            if getattr(self, "tf", None) is None:
                self.old = None
            super().add(g)
        finally:
            self.old = old
        if self.tf is None and self.count % 15 == 0 and not self.invalid:
            # Live broad searches compete for CPU with perception. Keep collecting
            # the current map above, and never defer a second alignment observation.
            broad = getattr(self, "matcher62", None) is not None and not self.explicit
            if broad and self.hyp is None and time.monotonic() < self.next_catalogue63:
                self.deferred63 += 1
                return
            # Never overwrite an old map on a single transform, or on ambiguous scenes.
            origin = self.origin
            shift = (
                (np.asarray(g.diag["odom30"][:2]) - origin[:2]) @ rot(origin[2]) / CELL
            )
            live = features(self.table)
            live = live[(abs(live - shift) < 48).all(axis=1)]
            info60 = dict(
                epoch=self.epoch, sample=self.count, features=len(live), candidates=[]
            )
            self.audit60.append(info60)
            if len(self.audit60) > 512:
                del self.audit60[0]
            if len(live) < 36:
                self.hyp = None
                self.status = "TOO_FEW_LIVE_FEATURES"
                info60["result"] = "TOO_FEW_LIVE_FEATURES"
                self.last60 = info60
                return
            matches = []
            hashes = set()
            for path in self.candidates():
                rec = dict(file=str(path.relative_to(self.base57)))
                info60["candidates"].append(rec)
                try:
                    ts = path.stat().st_mtime_ns
                    if path not in self.cache60 or self.cache60[path][0] != ts:
                        rows = unpack(path)
                        sig = hashlib.sha256(rows.tobytes()).digest()
                        if len(self.cache60) >= 48:
                            self.cache60.clear()
                        self.cache60[path] = (ts, rows, sig, features(rows))
                    _, rows, sig, landmarks = self.cache60[path]
                    if sig in hashes:
                        rec.update(reason="IDENTICAL_COPY")
                        continue
                    hashes.add(sig)
                    self.trials += 1
                    rec.update(features=len(landmarks))
                    if getattr(self, "matcher62", None) is not None:
                        from pipeline62 import fit

                        self.matching62 = True
                        try:
                            tf, stats = self.matcher62.submit(
                                fit, landmarks, live
                            ).result()
                            rec.update(stats)
                        finally:
                            self.matching62 = False
                    else:
                        tf = match60(landmarks, live, rec)
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    EOFError,
                    zipfile.BadZipFile,
                    cv2.error,
                ) as exc:
                    rec.update(reason="INVALID_MAP", error=type(exc).__name__)
                    continue
                if tf is not None:
                    matches.append((path, tf, rows, rec["score"]))
            if broad:
                self.next_catalogue63 = time.monotonic() + 8.
            best = winner60(matches)
            if best is None:
                self.status = "AMBIGUOUS_MAP" if matches else "NEW"
                self.hyp = None
                info60["result"] = (
                    "AMBIGUOUS_MAP"
                    if matches
                    else ("NO_MATCH" if info60["candidates"] else "NO_ARCHIVE")
                )
                self.last60 = info60
                return
            path, tf, rows = best
            info60["best"] = str(path.relative_to(self.base57))
            self.status = "LOCATING"
            if (
                self.hyp
                and self.hyp[0] == path
                and self.hyp[2] == hashlib.sha256(rows.tobytes()).digest()
                and similar(self.hyp[1], tf)
            ):
                new = self.base57 / "as2_shared" / path.parent.name
                new.mkdir(parents=True, exist_ok=True)
                old_partial = self.folder / f"{self.run}_{self.epoch}_partial.npz"
                self.folder = new
                self.name = new.name
                self.base = new / "current.npz"
                self.old = rows
                self.tf = tf
                self.source = str(path.relative_to(self.base57))
                self.prior = (
                    self.origin.copy(),
                    tf.copy(),
                    cKDTree(features(rows)),
                    self.epoch,
                )
                self.status = "ALIGNED"
                old_partial.unlink(missing_ok=True)
            self.hyp = path, tf, hashlib.sha256(rows.tobytes()).digest()
            info60["result"] = self.status
            self.last60 = info60
        if self.tf is not None and self.published is None:
            old = self.old
            # Publish immutable spatial indices to the planner. Recheck alignment periodically.
            obstacles = (old[:, 4] > 0) | (old[:, 3] > old[:, 2])
            trees = tuple(
                cKDTree(old[mask, :2])
                for mask in (obstacles, (~obstacles) & (old[:, 2] >= 3))
            )
            self.published = (
                self.epoch,
                self.origin.copy(),
                self.tf.copy(),
                trees,
                self.name,
            )
        if self.tf is not None and self.count % 60 == 0:
            from place47 import transform

            shift = (
                (np.asarray(g.diag["odom30"][:2]) - self.origin[:2])
                @ rot(self.origin[2])
                / CELL
            )
            live = features(self.table)
            live = live[(abs(live - shift) < 36).all(axis=1)]
            if len(live) >= 36:
                d = self.prior[2].query(transform(live, self.tf))[0]
                if (d <= 1.7).mean() < 0.70:
                    self.tf = self.prior = self.published = self.match = self.source = (
                        None
                    )
                    self.status = "LOCATING"
                    self.hyp = None
                    self.last60 = dict(
                        result="DRIFT", sample=self.count, epoch=self.epoch
                    )

    def hints(self, g, *, compact=False):
        pub = self.published
        if not pub or not g or (g.diag.get("map47") or {}).get("epoch") != pub[0]:
            return {}
        ep, origin, tf, trees, name = pub
        x, y, a = g.diag["odom30"]
        pt = (np.array([x, y]) - origin[:2]) @ rot(origin[2]) / CELL
        loc = pt @ rot(tf[2]).T + tf[:2]
        result = dict(name=name, epoch=ep)
        for key, tree in zip(("walls", "floor"), trees):
            uv = tree.data[tree.query_ball_point(loc, 58.0)]
            local = (uv - loc) @ rot(tf[2] + a - origin[2])
            cells = np.rint(local).astype(int)
            result[key] = cells if compact else cells.tolist()
        return result


def publish_ground(s, row, audit):
    """Project the same map revision into the base frame, once per scan."""
    from path6 import MID, N

    d, g = row["path"], row["map17"]
    m = d["map47"]
    def mask(cells):
        ij = np.asarray(cells, int).reshape(-1, 2) + MID
        out = np.zeros((N, N), bool)
        out[tuple(ij[((ij >= 0) & (ij < N)).all(axis=1)].T)] = True
        return out

    if not hasattr(s, "observed63"):
        s.occupied63 = mask(g.get("occ", []))
        s.warning63 = mask(g.get("weak", [])) | mask(g.get("drops", []))
        s.observed63 = mask(g.get("floor50", g.get("floor", [])))
    s.live_grid62 = g
    blocked = s.occupied63 | s.warning63 | s.body_mask(s.occ)
    legacy = "floor50" not in g
    if not d.get("registered") or m.get("reset") or not m.get("epoch"):
        s.history63.fill(False)
        legacy = False
    s.history63 &= ~blocked
    # Keep exact current returns. Do not round-trip the live scan via odometry.
    s.floor63[:] = (s.observed63 | s.history63) & ~blocked
    if legacy:
        # Compact records only carry directional evidence. A legacy rear
        # strip cannot certify a sidestep or be written back into the map.
        s.floor63 |= mask(m.get("side63", [])) & ~blocked
        s.history63 |= (mask(m.get("rear", [])) | mask(m.get("rear_brake63", []))) & ~blocked
    s.floor63.flags.writeable = s.history63.flags.writeable = False
    # Compact, read-only display layer. Never used to restore map evidence.
    from base64 import b64encode
    row["history63"] = b64encode(np.packbits(s.history63)).decode("ascii")
    audit.update(epoch=m.get("epoch"), revision=row.get("seq"),
                 ground_cells=int(s.floor63.sum()), history_cells=int(s.history63.sum()),
                 rear_history=int(s.history63[MID-15:MID+1, MID-10:MID+11].sum()))


def integrate(s, row):
    d = row["path"]
    m = d["map47"]
    audit = row["usage57"] = dict(rear_supported=0, prior_walls=0, prior_floor=0)
    # One local planning frame. Static archives only contribute costs.
    # Do not convert archive floor to a positive terrain or rear clearance.
    audit.update(
        current_occ=int(s.occ[1:-1, 1:-1].sum()),
        rear_history=len(m.get("rear", [])),
        prior_policy="OFF",
        prior_masked=0,
    )
    if hasattr(s, "history63"):
        publish_ground(s, row, audit)
    prior = row.get("place57") or {}
    if not prior:
        return
    if (
        not d.get("registered")
        or m.get("reset")
        or prior.get("epoch") != m.get("epoch")
        or not m.get("epoch")
    ):
        audit["prior_policy"] = "POSE_MISMATCH"
        return
    from grid50 import rot

    R = rot(s.yaw).T

    def mask(raw):
        q = np.asarray(raw, float).reshape(-1, 2)
        if not np.isfinite(q).all():
            raise ValueError("invalid map cells")
        idx = s.cells((q * D) @ R)
        idx = idx[((idx >= 0) & (idx < len(s.cost))).all(axis=1)]
        out = np.zeros_like(s.occ)
        out[tuple(idx.T)] = True
        return out

    g = row["map17"]
    observed = mask(g.get("floor50", g.get("floor", [])))
    blocked = (
        s.occ
        | mask(g.get("occ", []))
        | mask(g.get("weak", []))
        | mask(g.get("drops", []))
    )
    walls = mask(prior.get("walls", []))
    oldfloor = mask(prior.get("floor", []))
    # A wall is a route preference. Suppress only its stale cost where
    # overlapping current clear floor is actually observed and supported.
    suppress = walls & observed & s.known & ~blocked
    useful = walls & ~suppress & ~blocked
    bonus = oldfloor & ~s.known & ~blocked & ~walls
    audit.update(
        prior_policy="SOFT_ONLY",
        prior_walls=int(useful.sum()),
        prior_floor=int(bonus.sum()),
        prior_masked=int(suppress.sum() + (oldfloor & ~bonus).sum()),
    )
    if useful.any():
        s.cost += np.maximum(0, 0.48 - distances(useful)) * 2.0
    s.cost[bonus] -= 0.25


def inventory(root):
    root = Path(root)
    paths = sorted(root.rglob("current.npz"))
    # Use the actual discovery order, without creating an output directory.
    from types import SimpleNamespace

    selected = set(Catalogue.candidates(SimpleNamespace(base57=root, explicit=None)))
    seen = set()
    files = []
    for path in paths:
        r = dict(path=str(path.relative_to(root)))
        files.append(r)
        try:
            rows = unpack(path)
            r["features"] = len(features(rows))
            key = hashlib.sha256(rows.tobytes()).digest()
            if path not in selected:
                r["state"] = "SKIPPED_PATH_OR_NAME"
            elif r["features"] < 36:
                r["state"] = "TOO_FEW_FEATURES"
            elif key in seen:
                r["state"] = "IDENTICAL_COPY"
            else:
                r["state"] = "CANDIDATE"
                seen.add(key)
        except (ValueError, OSError, EOFError, zipfile.BadZipFile, KeyError):
            r["state"] = "INVALID"
    return dict(
        total=len(paths),
        unique=len(seen),
        files=files,
        versions=sum(p.name != "current.npz" for p in root.rglob("*.npz")),
    )
