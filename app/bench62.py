"""Controlled reader comparison only. No vision, planning, SDK or live timing."""

from pathlib import Path
import json, time, sys, os

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base.parent / "core"), str(base.parent)]
import cv2
import numpy as np
import link43, fast59, pipeline62


def run(kind, jpeg, raw, count=30):
    fds = {k: link43.allocate(k) for k in ("camera", "lidar")}

    def prepare(buf, stamp, seq, tc):
        time.sleep(0.030)
        return seq, stamp, len(buf)

    w = kind(fds, prepare)
    samples = []
    try:
        for i in range(1, count + 3):
            t = time.monotonic()
            link43.put(fds["lidar"], "lidar", i, t, t, i * 10, raw)
            time.sleep(0.024)
            link43.put(fds["camera"], "camera", i, t + 0.024, t, i * 10, jpeg)
            while True:
                item = w.take()
                if item:
                    break
                if time.monotonic() - t > 2:
                    raise TimeoutError(i)
                time.sleep(0.0005)
            if item[0][0] != i or item[2].result(timeout=2) != (i, i * 10, len(raw)):
                raise ValueError("scan mismatch")
            samples.append((time.monotonic() - t) * 1000)
            time.sleep(max(0, 0.100 - time.monotonic() + t))
    finally:
        w.close()
        for fd in fds.values():
            os.close(fd)
    return dict(
        frames=count,
        median_p95_ms=np.percentile(samples[2:], [50, 95]).round(2).tolist(),
        prefetched_including_warmup=getattr(w, "paired", 0),
    )


if __name__ == "__main__":
    cv2.setNumThreads(2)
    jpg = cv2.imencode(".jpg", np.zeros((1080, 1920, 3), np.uint8))[1].tobytes()
    raw = bytes(2112752)
    print(
        json.dumps(
            dict(
                scope="Synthetic Linux memfd input until JPEG and cloud both ready. 24ms camera delay and 30ms dummy preparation, 10 Hz, two warmups. No robot, inference or commands.",
                r661=run(fast59.Latest, jpg, raw),
                r662=run(pipeline62.Latest, jpg, raw),
            ),
            indent=2,
        )
    )
