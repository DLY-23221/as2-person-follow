"""R1 detection contract plus numeric overlap diagnostics, no change to tracking."""

from __future__ import annotations

import numpy as np
from follow.vision import Person, Vision
from identity43 import overlap
from camera62 import CLASSES


def observe(boxes, conf, features, masks):
    if len(boxes) < 2:
        return None
    info = dict(
        count=len(boxes),
        raw=[dict(box=list(map(int, b)), confidence=round(float(k), 4)) for b, k in zip(boxes, conf)],
        duplicate_like=False,
    )
    if len(boxes) != 2:
        return info
    a, b = boxes
    box_iou = overlap(a, b)

    def area(r):
        return max(0, r[2] - r[0]) * max(0, r[3] - r[1])

    inter = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    coverage = inter / max(1, min(area(a), area(b)))
    x, y, u, v = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
    m, n = (q[y:v, x:u] > 0 for q in masks)
    joint = int(np.count_nonzero(m & n))
    s0, s1 = int(np.count_nonzero(m)), int(np.count_nonzero(n))
    mi = joint / max(1, s0 + s1 - joint)
    mc = joint / max(1, min(s0, s1))
    cos = float(features[0] @ features[1])
    # Evidence tag only. Never merge two tracks or change the lock here.
    info.update(
        box_iou=round(box_iou, 4),
        box_smaller_covered=round(coverage, 4),
        mask_iou=round(mi, 4),
        mask_smaller_covered=round(mc, 4),
        pair_cos=round(cos, 5),
        duplicate_like=bool(
            coverage >= 0.90 and box_iou >= 0.55 and mi >= 0.65 and mc >= 0.90 and cos >= 0.80
        ),
    )
    return info


def box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Vision45(Vision):
    overlap_review = None
    scene_features = None
    scene_masks39 = ()
    segments = None

    def detect63(self, bgr, imgsz):
        """Only the detector can run ahead. Copy results back before the next prediction."""
        import time

        t_yolo = time.perf_counter()
        result = self.model.predict(
            bgr,
            verbose=False,
            device=self.device,
            imgsz=self.cfg["imgsz"] if imgsz is None else imgsz,
            classes=CLASSES,
            conf=self.cfg["min_conf"],
            retina_masks=True,
        )[0]
        elapsed = round(1000 * (time.perf_counter() - t_yolo), 3)
        raw = result.boxes.cpu().numpy()
        h, w = bgr.shape[:2]
        masks = result.masks.data.cpu().numpy() if result.masks is not None else []
        if len(masks) != len(raw) or (len(masks) and tuple(masks.shape[1:]) != (h, w)):
            raise ValueError("YOLO masks must have the same size and ordering as input detections")
        return bgr, imgsz, raw, masks, result.names, elapsed

    def __call__(self, bgr, on_segments=None, imgsz=None, *, force_reid=False, detected63=None):
        import time
        if detected63 is None:
            detected63 = self.detect63(bgr, imgsz)
        source, size, raw, masks, names, self.last_yolo_ms = detected63
        if source is not bgr or size != imgsz:
            raise ValueError("MIXED_IMAGE63")
        h, w = bgr.shape[:2]
        # One forward pass. Keep masks from this exact frame. Re-index only people
        # before feature extraction so an object can never become a Qwen candidate.
        self.segments = [
            (str(names[int(cls)]), masks[i])
            for i, (cls, score) in enumerate(zip(raw.cls, raw.conf))
            if score >= 0.40
        ]
        if on_segments is not None:
            on_segments(tuple(self.segments))
        only_person = raw.cls == 0
        dets = raw[only_person] if len(raw) else raw
        self.n_detected = len(dets)
        masks = [masks[i] for i in np.flatnonzero(only_person)]
        boxes, features = [], np.empty((len(dets), 257), dtype=np.float32)
        # ReID decimation: reuse the previous feature for a box that is still a
        # strong IoU match, so the OpenVINO encoder does not run every frame.
        reid_every = max(1, int(self.cfg.get("reid_every", 1)))
        frame_no = getattr(self, "_reid_frame", 0)
        prev_boxes = getattr(self, "_prev_boxes", None)
        prev_feat = getattr(self, "_prev_feat", None)
        do_encode = (
            force_reid or frame_no % reid_every == 0
            or not len(dets)
            or prev_boxes is None
            or len(prev_boxes) != len(dets)
        )
        t_reid = time.perf_counter()
        for i, box in enumerate(dets.xyxy):
            x1, y1, x2, y2 = np.rint(box).astype(int).clip([0, 0, 1, 1], [w - 1, h - 1, w, h]).tolist()
            if x2 <= x1 or y2 <= y1:
                raise ValueError("Empty person box")
            boxes.append((x1, y1, x2, y2))
        # Never lend the same cached appearance to two current detections.
        reuse = {}
        if not do_encode:
            for i, box in enumerate(boxes):
                matches = [j for j, prev in enumerate(prev_boxes) if box_iou(box, prev) >= .5]
                for j in matches:
                    reuse[j] = i if j not in reuse and len(matches) == 1 else None
        cached = {i: j for j, i in reuse.items() if i is not None}
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            features[i, 0] = i
            if i in cached:
                features[i, 1:] = prev_feat[cached[i]]
            else:
                features[i, 1:] = self.encoder(bgr[y1:y2, x1:x2])
        self.last_reid_ms = round(1000 * (time.perf_counter() - t_reid), 3)
        self._reid_frame = frame_no + 1
        if do_encode:
            self._prev_boxes = boxes.copy()
            self._prev_feat = features[:, 1:].copy()
        self.scene_masks39 = tuple(masks) if len(masks) > 1 else ()
        self.overlap_review = observe(boxes, dets.conf, features[:, 1:], masks)
        self.single_raw64 = (dict(box=list(boxes[0]), confidence=float(dets.conf[0]))
                             if len(boxes) == 1 else None)
        self.scene_features = features[:, 1:].copy() if self.overlap_review else None
        # Advance the tracker on empty frames too, so lost tracks actually age out.
        t_mot = time.perf_counter()
        tracks = self.tracks66(dets, bgr, features)
        self.last_mot_ms = round(1000 * (time.perf_counter() - t_mot), 3)
        persons = []
        for row in tracks:
            idx = int(row[-1])
            if self.overlap_review is not None:
                self.overlap_review["raw"][idx]["track_id"] = int(row[4])
            # Use the current segmentation's measured box, never a predicted mask.
            persons.append(
                Person(
                    int(row[4]),
                    boxes[idx],
                    float(dets.conf[idx]),
                    features[idx, 1:].copy(),
                    masks[idx].astype(bool),
                )
            )
        return persons

    def tracks66(self, dets, bgr, features):
        self.tracking_error66 = None
        try:
            return self.mot.update(dets, bgr, features)
        except np.linalg.LinAlgError as exc:
            from host43 import exception_site
            # An update may have touched several tracks before failing. Do
            # not use any of them or reset the global ID allocator. New
            # IDs must go through the normal identity recovery procedure.
            self.tracking_error66 = exception_site(exc, None)
            self.mot.tracked_stracks.clear()
            self.mot.lost_stracks.clear()
            self.mot.gmc.reset_params()
            self._prev_boxes = self._prev_feat = self.single_raw64 = None
            return []
