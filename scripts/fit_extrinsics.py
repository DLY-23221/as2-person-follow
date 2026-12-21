"""Fit base <- optical from surveyed point/pixel pairs. No robot connection."""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from follow.fusion import transform


def fit(c, raw, pixels):
    pts = transform(raw, c)
    if pts.shape[0] < 8 or np.linalg.matrix_rank(pts - pts.mean(axis=0), tol=1e-3) < 3:
        raise ValueError("至少 8 对非共面对应点，应覆盖多个深度与视角")
    w, h = c["size"]
    if (
        not np.isfinite(pts).all()
        or not np.isfinite(pixels).all()
        or (pixels < 0).any()
        or (pixels[:, 0] >= w).any()
        or (pixels[:, 1] >= h).any()
    ):
        raise ValueError("存在无效点或像素越界")
    K = np.asarray(c["K"], np.float64)
    D = np.asarray(c["D"], np.float64)
    ok, r, t, idx = cv2.solvePnPRansac(
        pts,
        pixels,
        K,
        D,
        reprojectionError=4.0,
        iterationsCount=500,
        flags=cv2.SOLVEPNP_EPNP,
        confidence=0.999,
    )
    if not ok or idx is None or len(idx) < max(8, len(pts) * 0.65):
        raise ValueError("内点不足，重新核对对应关系、内参、畸变模型与原始雷达坐标")
    idx = idx.ravel()
    r, t = cv2.solvePnPRefineLM(pts[idx], pixels[idx], K, D, r, t)
    rot = cv2.Rodrigues(r)[0]
    if np.any(((pts[idx] @ rot.T) + t.ravel())[:, 2] <= 0):
        raise ValueError("投影深度异常")
    residual = np.linalg.norm(cv2.projectPoints(pts, r, t, K, D)[0].reshape(-1, 2) - pixels, axis=1)
    c.update(R_base_optical=rot.T.tolist(), t_base_optical=(-rot.T @ t.ravel()).tolist(), verified=False)
    return idx, residual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="x,y,z,u,v  原始雷达坐标（米）和原始 RGB 像素")
    parser.add_argument("--config", default="configs/as2w.yaml")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf8"))
    with open(args.csv, encoding="utf-8-sig") as f:
        data = np.array([[float(r[k]) for k in ["x", "y", "z", "u", "v"]] for r in csv.DictReader(f)])
    if data.ndim != 2:
        parser.error("无有效数据")
    idx, errors = fit(cfg["calibration"], data[:, :3].copy(), data[:, 3:].copy())
    print("内点数", len(idx), "/", len(data))
    print("内点重投影误差中位数 / P95 (px)", np.quantile(errors[idx], [0.50, 0.95]).round(2))
    print("全部点误差 (px)", np.round(errors, 2).tolist())
    print("新配置未标为已验证。请用独立场景核对。")
    with Path(args.out).open("x", encoding="utf8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    main()
