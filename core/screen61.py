"""Fit a 16:9 HighGUI window inside the primary Linux work area. No extra Python packages."""

from __future__ import annotations
import math
import os
import re
import subprocess


def query(*argv):
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "XAUTHORITY", "DISPLAY", "XDG_RUNTIME_DIR")
        if k in os.environ
    }
    try:
        return subprocess.run(
            argv,
            env={**env, "LC_ALL": "C"},
            timeout=0.6,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        ).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""


def work_area(monitors, properties):
    displays = []
    for line in monitors.splitlines():
        m = re.search(r"(\d+)(?:/\d+)?x(\d+)(?:/\d+)?([+-]\d+)([+-]\d+)(?:\s|$)", line)
        if m:
            w, h, x, y = map(int, m.groups())
            if w >= 240 and h >= 200:
                displays.append(("*" in line[: m.start()], x, y, w, h))
    if displays:
        _, x, y, w, h = max(displays, key=lambda d: d[0])
    else:
        x = y = w = h = 0
    data = {}
    for line in properties.splitlines():
        name, sep, value = line.partition("=")
        if sep:
            data[name.split("(")[0].strip()] = [int(s) for s in re.findall(r"-?\d+", value)]
    desk = (data.get("_NET_CURRENT_DESKTOP") or [0])[0]
    areas = data.get("_NET_WORKAREA", [])
    i = 4 * desk if 0 <= desk and 4 * desk + 4 <= len(areas) else 0
    if len(areas) >= i + 4:
        ax, ay, aw, ah = areas[i : i + 4]
        if aw >= 240 and ah >= 200:
            if not w:
                return ax, ay, aw, ah
            left, top = max(ax, x), max(ay, y)
            right, bottom = min(ax + aw, x + w), min(ay + ah, y + h)
            if right - left >= 240 and bottom - top >= 200:
                return left, top, right - left, bottom - top
    return (x, y, w, h) if w else None


def desktop():
    if not os.environ.get("DISPLAY"):
        return None
    monitor = query("xrandr", "--listactivemonitors") or query("xrandr", "--listmonitors")
    return work_area(monitor, query("xprop", "-root", "_NET_CURRENT_DESKTOP", "_NET_WORKAREA"))


def qt_scale():
    factor = 1.0
    for key in ("QT_SCALE_FACTOR", "QT_SCREEN_SCALE_FACTORS"):
        try:
            scale = float(os.environ.get(key, "1").split(";")[0].split("=")[-1])
            if math.isfinite(scale) and 1 < scale <= 4:
                factor *= scale
        except ValueError:
            pass
    return min(4.0, factor)


def fit(area, width=None, scale=1.0):
    # xrandr and _NET_WORKAREA usually already contain the logical desktop size.
    # Leave room for Ubuntu title bar and shell panels even if work-area hints are absent.
    if area:
        x, y, w, h = (int(i / scale) for i in area)
        maximum = min(w - 60, (h - 116) * 16 // 9)
        target = min(width or 1120, maximum)
    else:
        target = width or 800
    size = max(20, int(target) // 16)
    win_w, win_h = size * 16, size * 9
    if area:
        return win_w, win_h, x + max(8, (w - win_w) // 2), y + max(12, (h - win_h) // 2 - 15)
    return win_w, win_h, 36, 44
