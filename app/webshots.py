"""Offline AS2 routes.html screenshots. Dedicated temporary browser, no listening port."""
import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time


def browser():
    for name in ("microsoft-edge", "google-chrome", "chromium", "chromium-browser"):
        if path := shutil.which(name):
            return path
    raise RuntimeError("需要本机 Edge、Chrome 或 Chromium 才能导出网页截图")


class Page:
    def __init__(self, channel):
        self.channel = channel
        self.buffer = bytearray()
        self.serial = 0
        self.session = None

    def call(self, method, **params):
        self.serial += 1
        message = dict(id=self.serial, method=method, params=params)
        if self.session:
            message["sessionId"] = self.session
        self.channel.sendall(json.dumps(message).encode() + b"\0")
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            if 0 not in self.buffer:
                part = self.channel.recv(262144)
                if not part:
                    raise RuntimeError("无头浏览器已退出")
                self.buffer.extend(part)
                continue
            line, _, self.buffer = self.buffer.partition(b"\0")
            reply = json.loads(line)
            if reply.get("id") != self.serial:
                continue
            if "error" in reply:
                raise RuntimeError(str(reply["error"]))
            return reply["result"]
        raise TimeoutError(method)

    def evaluate(self, expression):
        result = self.call("Runtime.evaluate", expression=expression,
                           returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError("回放网页渲染失败")
        return result["result"]["value"]

    def open(self, file):
        target = self.call("Target.createTarget", url="about:blank")
        self.session = self.call("Target.attachToTarget", **target, flatten=True)["sessionId"]
        self.call("Emulation.setDeviceMetricsOverride", width=1152, height=1080,
                  deviceScaleFactor=1, mobile=False)
        self.call("Network.enable")
        self.call("Network.setBlockedURLs", urls=["http://*", "https://*"])
        self.call("Page.navigate", url=file.resolve().as_uri())
        deadline = time.monotonic() + 20
        while not self.evaluate("typeof rows !== 'undefined' && !!rows?.length && document.readyState==='complete'"):
            if time.monotonic() >= deadline:
                raise TimeoutError("未加载 AS2 回放页")
            time.sleep(.05)
        return self.evaluate("rows.map((r,i)=>[i,r.seq,r.t??i/10])")

    def screenshot(self, index):
        self.evaluate(f"""(async()=>{{
            show({int(index)});
            await document.fonts.ready;
            await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
            return true;
        }})()""")
        result = self.call("Page.captureScreenshot", format="png", fromSurface=True,
                           captureBeyondViewport=False)
        return base64.b64decode(result["data"])


def selected(rows, every):
    due = rows[0][2]
    for i, seq, t in rows:
        if t + 1e-6 >= due:
            yield i, seq, t
            due += (1 + int(max(0., t - due) / every)) * every


def capture(file, out, every):
    if file.name != "routes.html" or not file.is_file():
        raise FileNotFoundError("没有本次任务的 routes.html")
    local, child = socket.socketpair()
    with local, child, tempfile.TemporaryDirectory(prefix="as2-web-") as profile:
        local.settimeout(25)
        fd = child.fileno()
        # Chromium's private pipe uses fd 3 for commands and fd 4 for replies.
        args = ["bash", "-c", f'exec 3<&{fd} 4>&{fd}; exec "$@"', "as2-web",
                browser(), "--headless=new", "--remote-debugging-pipe", "--disable-gpu",
                "--disable-extensions", "--disable-background-networking", "--no-first-run",
                "--no-default-browser-check", f"--user-data-dir={profile}", "about:blank"]
        env = {key: os.environ[key] for key in ("PATH","HOME","LANG","LC_ALL","XDG_RUNTIME_DIR")
               if key in os.environ}
        process = subprocess.Popen(args, env=env, pass_fds=(fd,), stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        child.close()
        try:
            page = Page(local)
            rows = page.open(file)
            out.mkdir()
            count = 0
            with (out/"frames.csv").open("x") as log:
                print("index,seq,seconds", file=log)
                for i, seq, t in selected(rows, every):
                    data = page.screenshot(i)
                    (out/f"{count:06d}.png").write_bytes(data)
                    print(f"{count},{seq},{t:.6f}", file=log)
                    count += 1
            return count
        finally:
            local.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)
