"""Local camera spool, HUD snapshots and offline exports. No SDK, motion or network client."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading

FPS = 10
MIN_FREE = 2 * 1024**3


def interval(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < .1:
        raise argparse.ArgumentTypeError("截图间隔必须为至少 0.1 秒的有限数")
    return seconds


class Recorder:
    """One bounded writer. Only immutable JPEG bytes and finished HUDs enter this queue."""
    def __init__(self, folder, every):
        self.directory = folder / "media"
        self.directory.mkdir(mode=0o700)
        (self.directory/"hud").mkdir()
        self.every = every
        self.queue = queue.Queue(12)
        self.origin = self.due = None
        self.video_count = self.hud_count = self.dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._write, name="as2-media", daemon=True)
        self.thread.start()

    def _offer(self, item):
        if self.error is not None:
            return False
        try:
            self.queue.put_nowait(item)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def camera(self, seq, t, jpeg):
        if self.origin is None:
            self.origin = self.due = t
        self._offer(("camera", seq, t-self.origin, jpeg))

    def hud(self, seen, image):
        if self.due is None or not seen or seen["t"] < self.due:
            return
        if self._offer(("hud", seen["seq"], seen["t"]-self.origin, image)):
            self.due += (1 + int((seen["t"]-self.due)/self.every)) * self.every

    def _write(self):
        import cv2
        root = self.directory
        try:
            with (root/"camera.mjpg").open("xb") as raw, \
                 (root/"camera.csv").open("x", buffering=1) as index, \
                 (root/"hud/frames.csv").open("x", buffering=1) as images:
                print("seq,seconds,bytes", file=index)
                print("index,seq,seconds", file=images)
                while True:
                    item = self.queue.get()
                    if item is None:
                        return
                    kind, seq, t, data = item
                    if (self.video_count + self.hud_count) % 30 == 0 and shutil.disk_usage(root).free < MIN_FREE:
                        raise OSError("剩余空间不足 2 GiB，已停止录制")
                    if kind == "camera":
                        raw.write(data)
                        print(f"{seq},{t:.6f},{len(data)}", file=index)
                        self.video_count += 1
                    else:
                        path = root/"hud"/f"{self.hud_count:06d}.jpg"
                        if not cv2.imwrite(str(path), data, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                            raise OSError("界面截图写入失败")
                        print(f"{self.hud_count},{seq},{t:.6f}", file=images)
                        self.hud_count += 1
        except Exception as exc:
            self.error = str(exc)
            print("本机录制停止", self.error, flush=True)

    def close(self):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        result = dict(camera=self.video_count, hud=self.hud_count, dropped=self.dropped,
                      interval_s=self.every, error=self.error)
        print("本机录制", result, self.directory, flush=True)
        return result


def timed_jpegs(root):
    """Render on a 10 Hz clock. Keep elapsed time when a camera sample is missing."""
    with (root/"camera.mjpg").open("rb") as raw, (root/"camera.csv").open() as index:
        previous = None
        tick = 0
        for row in csv.DictReader(index):
            n = int(row["bytes"])
            if not 0 < n <= 2*1024**2:
                raise ValueError("无效的 JPEG 长度")
            image = raw.read(n)
            if len(image) != n:
                raise ValueError("视频临时文件不完整")
            target = round(float(row["seconds"])*FPS)
            if previous is not None:
                while tick < target:
                    yield previous
                    tick += 1
            previous = image
        if previous is not None:
            yield previous


FF = ["ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-filter_threads", "1"]


def video(root):
    dst = root/"first_person.mp4"
    if dst.exists():
        return
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        movie = Path(tmp)/dst.name
        args = FF + ["-threads","1","-f","mjpeg","-framerate",str(FPS),"-i","pipe:0",
                     "-an","-c:v","libx264","-threads","3","-preset","veryfast",
                     "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin:
                for jpeg in timed_jpegs(root):
                    encoder.stdin.write(jpeg)
        if encoder.returncode:
            raise RuntimeError("MP4 编码失败，已保留 camera.mjpg 和时间索引")
        movie.rename(dst)
    print("第一视角视频", dst, flush=True)


def gif(source, extension, fps, dst):
    if not (source/f"000000.{extension}").is_file():
        return
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        palette = str(Path(tmp)/"colors.png")
        out = Path(tmp)/"output.gif"
        inputs = FF + ["-threads","1","-framerate",str(fps),"-i",str(source/f"%06d.{extension}")]
        scale = "scale=900:-2:flags=lanczos"
        # Two passes avoid buffering every image in RAM during long experiments.
        subprocess.run(inputs + ["-vf",scale+",palettegen","-threads","1",palette], check=True)
        subprocess.run(inputs + ["-i",palette,"-filter_complex_threads","1","-filter_complex",
                       f"[0:v]{scale}[s];[s][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                       "-loop","0",str(out)], check=True)
        out.replace(dst)
    print("动图", dst, flush=True)


def export(folder, every=3., fps=3, *, recorded=False):
    from webshots import capture
    root = folder/"media"
    root.mkdir(mode=0o700, exist_ok=True)
    failures = []

    def attempt(name, fn):
        try:
            fn()
        except Exception as exc:
            failures.append(name)
            print(name, "导出失败", str(exc)[:350], flush=True)

    if (root/"camera.mjpg").is_file() and not (root/"first_person.mp4").exists():
        attempt("视频", lambda: video(root))
        if recorded and (root/"first_person.mp4").is_file():
            # Only retire this session's temporary stream after a successful encode.
            (root/"camera.mjpg").unlink()
    attempt("跟随界面", lambda: gif(root/"hud","jpg",fps,root/"hud.gif"))
    web = root/"web"
    if (folder/"routes.html").is_file():
        def render_page():
            with tempfile.TemporaryDirectory(dir=root) as temp:
                frames = Path(temp)/"web"
                count = capture(folder/"routes.html", frames, every)
                target = web if not web.exists() else root/datetime.now().strftime("web_%Y%m%d_%H%M%S_%f")
                frames.rename(target)
                print("回放网页截图", count, target, flush=True)
                gif(target,"png",fps,target.with_suffix(".gif"))
        attempt("网页", render_page)
    elif web.is_dir():
        attempt("网页", lambda: gif(web,"png",fps,root/"web.gif"))
    else:
        print("未找到 routes.html，跳过网页截图。", flush=True)
    return not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本机 AS2 实验目录媒体导出，不连接机器人")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--shot-every", type=interval, default=3.)
    parser.add_argument("--gif-fps", type=int, choices=range(1,16), default=3)
    options = parser.parse_args()
    if not options.folder.is_dir() or not any((options.folder/f).exists() for f in ("routes.html","media")):
        parser.error("请指定含 routes.html 或 media 的本机实验目录")
    raise SystemExit(0 if export(options.folder, options.shot_every, options.gif_fps) else 1)
