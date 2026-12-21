"""Associate the actual colliding points with this RGB frame. No motion control."""

import numpy as np
import cv2
from camera62 import pixels


def evidence(row, local, segments):
    """Every point in a blocking cell, before the numeric export cap.
    local has body XYZ, signed height, grid coordinates and drop flag.
    """
    sw = row.get("sweep17", {})
    hits = sw.get("hits", [])
    blank = np.empty((0, 2), np.int32)
    if not hits or local is None:
        return None
    flat = np.asarray(hits, dtype=int)
    sel = np.isin(local[:, 4].astype(int) * 128 + local[:, 5].astype(int), flat[:, 0] * 128 + flat[:, 1])
    p = local[sel]
    n = len(p)
    if n:
        idx, uv = pixels(p[:, 0], p[:, 1], p[:, 3], row["path"]["plane"])
        mm = np.rint(1000 * p[:, 3]).astype(int)
    else:
        idx, uv = np.empty(0, int), blank
        mm = np.array([], int)
    matched = np.zeros(len(uv), bool)
    counts = {}
    if len(uv):
        for name, mask in segments or ():
            hit = mask[uv[:, 1], uv[:, 0]] > 0
            if hit.any():
                counts[name] = counts.get(name, 0) + int(hit.sum())
                matched |= hit
    state = (
        "NO_POINTS"
        if not n
        else "OUTSIDE_PROJECTION"
        if not len(idx)
        else "MASK_HIT"
        if matched.any()
        else "PARTIAL_NO_MATCH"
        if len(idx) < n
        else "NO_MASK_MATCH"
    )
    row["rgb18"] = dict(
        state=state,
        points=n,
        projected=len(idx),
        matched=int(matched.sum()),
        labels=counts,
        drop_points=int(p[:, 6].sum()),
        height_mm=[int(mm.min()), int(mm.max())] if n else [],
        cells_reported=len(hits),
        hit_cap_reached=len(hits) >= 16,
    )

    def sparse(uv):
        if not len(uv):
            return blank
        return uv[np.unique(uv // 14, axis=0, return_index=True)[1][:96]]

    return sparse(uv[~matched]), sparse(uv[matched])


class Snapshots:
    """Write only opt-in, preview-only, bounded, annotated frames to the public report."""

    def __init__(self, args, out):
        self.enabled = bool(getattr(args, "save_images", False))
        if self.enabled and (args.live or args.mode != "observe"):
            raise ValueError("PREVIEW_ONLY")
        self.path = out / "images"
        if self.enabled:
            self.path.mkdir(exist_ok=True)
        self.files = []
        self.interval = max(1.5, float(getattr(args, "seconds", 0.0) or 0.0) / 21.0)
        self.last = -100.0
        self.memo = set()
        self.failed = 0
        self.saved = 0

    def add(self, row, hud, ready=None):
        if not self.enabled or self.saved >= 24:
            return
        label = row.get("rgb18", {}).get("state", row["follow6"]["why"])
        if row.get("path", {}).get("assoc20", {}).get("result") == "DEPTH_CONFLICT":
            label = "DEPTH_CONFLICT"
        delta = row["t_s"] - self.last
        if delta < (0.30 if label not in self.memo else self.interval):
            return
        self.last = row["t_s"]
        self.memo.add(label)
        file = self.path / ("%06d_review.jpg" % row["seq"])
        try:
            if not cv2.imwrite(str(file), hud, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise OSError("snapshot")
        except (cv2.error, OSError):
            self.failed += 1
        else:
            self.saved += 1
            self.files.append(file)
            if ready is not None and ready[0] == row["seq"] and ready[1] == row["stamp_ns"]:
                from target22 import crop

                dest = self.path / ("%06d_points.npz" % row["seq"])
                points, dt = crop(ready[2], ready[3])
                try:
                    np.savez_compressed(
                        dest, xyz_body=points, time_to_end_s=dt, stamp_ns=np.int64(ready[1])
                    )
                    self.files.append(dest)
                    row["cloud22"] = "images/" + dest.name
                except OSError:
                    self.failed += 1
            row["review_image"] = "images/" + file.name

    def summary(self):
        return dict(
            enabled=self.enabled,
            saved=self.saved,
            clouds=len(self.files) - self.saved,
            failed=self.failed,
        )
