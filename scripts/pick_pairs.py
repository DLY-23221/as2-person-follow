"""Match a projected lidar return on the left to the true RGB pixel on the right."""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from follow.fusion import Fusion


def projected_sample(root, stem, fuser, rc):
    im = cv2.imread(str(root / "frames" / f"{stem}.jpg"))
    if im is None or im.shape[:2] != fuser.size[::-1]:
        raise ValueError("相机分辨率与配置不一致")
    with np.load(root / "points" / f"{stem}.npz", allow_pickle=False) as f:
        _, uv, base = fuser.project(f["xyz"])
    if not len(base):
        raise ValueError("没有可投影点")
    c = fuser.cal
    raw = (base - fuser.cal["t_base_lidar"]) @ np.linalg.inv(np.array(c["R_base_lidar"]).T)
    d = np.linalg.norm(base[:, :2], axis=1)
    mask = (d >= rc[0]) & (d <= rc[1])
    uv, d, raw = uv[mask], d[mask], raw[mask]
    if len(d) == 0:
        raise ValueError("选定距离内无有效投影点")
    colors = cv2.applyColorMap(
        (np.clip((d - rc[0]) / (rc[1] - rc[0]), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO
    ).reshape(-1, 3)
    left = im.copy() // 3
    order = np.argsort(-d)
    left[uv[order, 1], uv[order, 0]] = colors[order]
    return im, left, uv, d, raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("capture", type=Path)
    p.add_argument("--config", default="configs/as2w.yaml")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--range", type=float, nargs=2, default=[0.55, 6.5])
    p.add_argument("--width", type=int, default=1600)
    args = p.parse_args()
    if args.out.exists():
        p.error("请指定一个新的 CSV 文件名")
    if args.range[1] <= args.range[0] or args.width < 800:
        p.error("无效距离或显示宽度")
    fuser = Fusion(yaml.safe_load(Path(args.config).read_text()))
    names = sorted(f.stem for f in (args.capture / "points").glob("*.npz"))
    if not names:
        p.error("没有采集的点云对")
    w, h = fuser.size
    half = args.width // 2
    height = round(half * h / w)
    rows = []
    index = 0
    name = "LiDAR pixel (left)  |  matched RGB pixel (right)"
    cv2.namedWindow(name)
    while True:
        im, left, uv, d, raw = projected_sample(args.capture, names[index], fuser, args.range)
        chosen = []

        def click(event, x, y, flags, userdata):
            if event == cv2.EVENT_RBUTTONDOWN:
                chosen.clear()
                return
            if event != cv2.EVENT_LBUTTONDOWN or y >= height:
                return
            pixel = np.array([(x % half) * w / half, y * h / height])
            if x < half:
                dist = np.linalg.norm(uv - pixel, axis=1)
                near = np.flatnonzero(dist < dist.min() + 0.1)
                j = near[np.argmin(d[near])]
                if dist[j] < 16:
                    chosen[:] = [j]
            elif chosen:
                j = chosen.pop()
                rows.append([*raw[j].tolist(), *pixel.tolist(), names[index]])

        cv2.setMouseCallback(name, click)
        while True:
            a = left.copy()
            b = im.copy()
            for row in rows:
                if row[-1] == names[index]:
                    cv2.drawMarker(
                        b, tuple(np.rint(row[3:5]).astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 22, 3
                    )
            if chosen:
                cv2.circle(a, tuple(uv[chosen[0]]), 13, (0, 255, 255), 3)
            panel = np.hstack([cv2.resize(x, (half, height), interpolation=cv2.INTER_AREA) for x in (a, b)])
            panel = cv2.copyMakeBorder(panel, 0, 60, 0, 0, cv2.BORDER_CONSTANT)
            info = f"Frame {names[index]}   pairs {len(rows)}   n/p frame   u undo   s save   q exit"
            if chosen:
                info += f"    range {d[chosen[0]]:.2f}m"
            cv2.putText(
                panel,
                info,
                (20, height + 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (246, 246, 246),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(name, panel)
            key = cv2.waitKey(35) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                return
            if key in (ord("n"), ord("p")):
                index = (index + (1 if key == ord("n") else -1)) % len(names)
                break
            if key == ord("u") and rows:
                rows.pop()
            if key == ord("s") and rows:
                with args.out.open("x", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["x", "y", "z", "u", "v", "frame"])
                    writer.writerows(rows)
                print("Saved", args.out, len(rows))
                return


if __name__ == "__main__":
    main()
