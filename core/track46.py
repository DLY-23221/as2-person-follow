"""Ephemeral multi-view gallery. Neither ID nor predicted geometry can select a person alone."""

from collections import deque
import numpy as np
from scene55 import cos, separated, box_ok
from identity43 import overlap


def adjacent(a, b):
    return bool(
        a and b and a[0] == b[0] and a[3] == b[3] and a[1] + 1 == b[1] and 0.04 <= b[2] - a[2] <= 0.165
    )


def predicted(a, b, c):
    # Translate the last measured box with its previous centre velocity.
    if not adjacent(a, b) or not adjacent(b, c):
        return 0.0
    factor = (c[2] - b[2]) / (b[2] - a[2])
    shift = [0.5 * factor * (b[4][j] + b[4][j + 2] - a[4][j] - a[4][j + 2]) for j in (0, 1)]
    return overlap([x + shift[j % 2] for j, x in enumerate(b[4])], c[4])


def isolated(r, cur, p, cfg):
    rows = r["identity"]["candidates"]
    if p.get("gate") != "ELIGIBLE" or tuple(p["box"]) != cur[4] or p["id"] != cur[3]:
        return False
    if not all(cos(p.get(k)) for k in ("recent_cos", "anchor_cos", "combined_cos")):
        return False
    if abs(0.45 * p["anchor_cos"] + 0.55 * p["recent_cos"] - p["combined_cos"]) > 0.0001:
        return False
    raw = (r.get("overlap_review") or {}).get("raw", [])
    if r["detector_count"] == 1:
        return len(rows) == 1 and not raw
    if (
        len(raw) != r["detector_count"]
        or len(rows) > len(raw)
        or sum(q.get("track_id") == cur[3] for q in raw) != 1
    ):
        return False
    if any(
        not cos(q.get("combined_cos")) or p["combined_cos"] - q["combined_cos"] < cfg["recover_margin"]
        for q in rows
        if q["id"] != cur[3]
    ):
        return False
    return all(
        box_ok(q.get("box"))
        and (tuple(q["box"]) == cur[4] if q.get("track_id") == cur[3] else separated(cur[4], q["box"]))
        for q in raw
    )


class VisualMemory:
    def __init__(self):
        self.key = None
        self.gallery = deque(maxlen=8)
        self.boxes = deque(maxlen=2)
        self.run = deque(maxlen=3)

    def remember(self, cur, p, feat, learn):
        if not cur or not p or self.key != (cur[0], cur[3]):
            return
        if not self.boxes or self.boxes[-1][0] != cur:
            self.boxes.append((cur, p.get("combined_cos")))
        if learn and p["combined_cos"] > 0.66 and p["recent_cos"] > 0.66:
            v = np.asarray(feat)
            n = np.linalg.norm(v)
            if n > 0 and np.isfinite(n):
                v = v / n
                if not any(float(v @ x) > 0.93 for x in self.gallery):
                    self.gallery.append(v.copy())

    def review(self, r, cur, p, cfg, link, features=None):
        if cur is None or p is None:
            self.run.clear()
            self.boxes.clear()
            return
        key = cur[0], cur[3]
        if self.key != key:
            self.__init__()
            self.key = key
        if not isolated(r, cur, p, cfg):
            self.run.clear()
            return
        g = -1.0
        if self.gallery and features and cur[3] in features:
            scores = {tid: max(float(f @ x) for x in self.gallery) for tid, f in features.items()}
            g = scores.pop(cur[3])
            if not cos(g) or any(not cos(z) or z >= g - cfg["recover_margin"] for z in scores.values()):
                g = -1.0
        note = link["memory46"] = dict(views=len(self.gallery), best=round(g, 4) if g > -1 else None)
        floor = cfg["same_id_min_cos"]
        strong = cfg["recover_min_cos"]
        score = p["combined_cos"]
        prev = r["identity"]["previous_state"]
        if self.run and (not adjacent(self.run[-1], cur) or overlap(self.run[-1][4], cur[4]) < 0.5):
            self.run.clear()
        gap = prev == "TRACK" and (r["identity"].get("last_seen_age_s") or 0) > 0.22
        seed = max(g, p["anchor_cos"], p["recent_cos"]) >= strong
        support = bool(self.run) and min(p["anchor_cos"], p["recent_cos"]) >= floor
        if (gap or prev in ("LOST", "CONFIRM")) and (seed or support) and score >= floor:
            self.run.append(cur)
            note["hits"] = len(self.run)
            if len(self.run) >= cfg["recover_frames"]:
                link.update(track=cur[3], return46=True, reason="MULTIVIEW_RETURN")
                self.run.clear()
            return
        self.run.clear()
        if link.get("continuation") or prev != "TRACK" or len(self.boxes) < 2:
            return
        (a, sa), (b, sb) = self.boxes
        if not adjacent(a, b) or not adjacent(b, cur) or not cos(sa) or not cos(sb):
            return
        iou = overlap(b[4], cur[4])
        pred = predicted(a, b, cur)
        note.update(pred_iou=round(pred, 4), last_iou=round(iou, 4))
        if iou < 0.40 or round(max(iou, pred), 3) < 0.65:
            return
        if min(score, p["recent_cos"]) >= floor or (
            g >= strong and score >= floor - cfg["recover_margin"]
        ):
            why = "PREDICTED_LINK"
        elif (
            iou >= 0.65
            and pred >= 0.65
            and min(score, p["recent_cos"]) >= floor - cfg["recover_margin"]
            and min(sa, sb) >= floor
        ):
            why = "ONE_WEAK_VIEW"
        else:
            return
        link.update(track=cur[3], continuation=True, linked=True, reason=why, linked46=True)
