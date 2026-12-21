"""YOLO11s-seg + person ReID + BoT-SORT. No command I/O."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Person:
    tid: int
    box: tuple[int, int, int, int]
    confidence: float
    feat: np.ndarray
    mask: np.ndarray | None = None

    def snapshot(self):
        return Person(self.tid, self.box, self.confidence, self.feat.copy())


class PersonEncoder:
    """Open Model Zoo 0288. Input is BGR in the original 0..255 range."""

    def __init__(self, path):
        import openvino as ov

        self.net = ov.Core().compile_model(str(path), "CPU", {"INFERENCE_NUM_THREADS": 2})
        if list(self.net.input().shape) != [1, 3, 256, 128]:
            raise ValueError("ReID model input shape mismatch")

    def __call__(self, crop):
        blob = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)
        x = np.ascontiguousarray(blob.transpose(2, 0, 1)[None], dtype=np.float32)
        f = self.net([x])[0].reshape(-1).copy()
        norm = np.linalg.norm(f)
        if f.shape != (256,) or not np.isfinite(norm) or norm < 1e-6:
            raise ValueError("Invalid person embedding")
        return f / norm


def tracker_factory(params):
    from ultralytics.trackers.bot_sort import BOTSORT, BOTrack

    # Each row of feats is [original detection index, 256-vector].
    # The low/high confidence splits in BYTETracker subset both arrays together.
    class IndexedBoTSORT(BOTSORT):
        def init_track(self, results, img=None):
            if not len(results):
                return []
            if img.shape != (len(results), 257):
                raise ValueError("ReID/detection count mismatch")
            items = []
            for xywh, score, cls, data in zip(results.xywh, results.conf, results.cls, img):
                tr = BOTrack(np.r_[xywh, data[0]], score, cls)
                # In 8.3.253, feature history is ready after BOTrack.__init__.
                tr.update_features(data[1:].copy())
                items.append(tr)
            return items

    if not params["with_reid"] or params["model"] != "auto":
        raise ValueError("This integration passes precomputed 0288 features to BoT-SORT")
    # keep buffer in processed frames, independent of camera nominal FPS
    return IndexedBoTSORT(SimpleNamespace(**params), frame_rate=30)


class Vision:
    def __init__(self, cfg, device="auto"):
        os.environ.setdefault("YOLO_AUTOINSTALL", "False")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        import torch
        from ultralytics import YOLO

        self.cfg = cfg
        self.device = ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("未检测到 CUDA。可先用 --device cpu 做离线测试。")
        if self.device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        cv2.setNumThreads(1)
        paths = [ROOT / cfg["weights"], ROOT / cfg["reid"]]
        if not all(p.is_file() for p in paths + [paths[1].with_suffix(".bin")]):
            raise FileNotFoundError("缺少模型，请先运行 python scripts/weights.py")
        self.model = YOLO(str(paths[0]), task="segment")
        self.encoder = PersonEncoder(paths[1])
        self.mot = tracker_factory(cfg["tracker"])
        self.n_detected = 0

    def __call__(self, bgr):
        result = self.model.predict(
            bgr,
            verbose=False,
            device=self.device,
            imgsz=self.cfg["imgsz"],
            classes=[0],
            conf=self.cfg["min_conf"],
            retina_masks=True,
        )[0]
        dets = result.boxes.cpu().numpy()
        self.n_detected = len(dets)
        h, w = bgr.shape[:2]
        masks = result.masks.data.cpu().numpy() if result.masks is not None else []
        if len(masks) != len(dets) or (len(masks) and tuple(masks.shape[1:]) != (h, w)):
            raise ValueError("YOLO masks must have the same size and ordering as input detections")
        boxes, features = [], np.empty((len(dets), 257), dtype=np.float32)
        for i, box in enumerate(dets.xyxy):
            x1, y1, x2, y2 = np.rint(box).astype(int).clip([0, 0, 1, 1], [w - 1, h - 1, w, h]).tolist()
            if x2 <= x1 or y2 <= y1:
                raise ValueError("Empty person box")
            boxes.append((x1, y1, x2, y2))
            features[i, 0] = i
            features[i, 1:] = self.encoder(bgr[y1:y2, x1:x2])
        # Advance the tracker on empty frames too, so lost tracks actually age out.
        tracks = self.mot.update(dets, bgr, features)
        persons = []
        for row in tracks:
            idx = int(row[-1])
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
