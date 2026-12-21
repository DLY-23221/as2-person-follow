"""AS2 R6.48. Resizable 16:9 view, fixed source coordinates for both drawing and mouse events."""

from __future__ import annotations
import cv2
import numpy as np
import time
from limits6 import FRAME_MAX
from camera62 import ground_path
from screen61 import desktop, fit, qt_scale

TITLE = "AS2 | R6.48"
W, H = 1280, 720
# The camera is resized only for display. Target position and depth still use 1920 x 1080.
VIEW_W, VIEW_H, VIEW_TOP = 992, 558, 100
KEYS = (
    ("start", "START FOLLOW", "F"),
    ("low", "SET LOW", "L"),
    ("stop", "STOP", "S"),
    ("quit", "QUIT", "Q"),
)
RECTS = {op: (16 + i * 315, 13, 318 + i * 315, 85) for i, (op, _, _) in enumerate(KEYS)}
COLORS = {"start": (76, 130, 27), "low": (161, 99, 24), "stop": (63, 49, 183), "quit": (90, 72, 57)}
BG = (31, 25, 20)
WHITE = (246, 243, 237)
BLUE = (246, 199, 122)
GREEN = (126, 241, 109)
AMBER = (62, 201, 255)
GRAY = (188, 175, 158)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def allowed(status, mode):
    state = {"stop", "quit"}
    if mode == "test":
        return state | {"start", "low"}
    if mode == "follow" and not status.get("active", True):
        if status.get("why") in ("READY", "STABILIZING") and status.get("can_start") is True:
            state.add("start")
        if status.get("why") == "NEED_LOW" and status.get("can_low"):
            state.add("low")
    return state


def button_at(x, y):
    # HighGUI returns image coordinates even when Qt scales or letterboxes the image.
    return next((name for name, (l, t, r, b) in RECTS.items() if l <= x <= r and t <= y <= b), None)


def label(img, x, y, value, color=WHITE, scale=0.80, limit=None, weight=2):
    s = str(value)
    if limit:
        width = cv2.getTextSize(s, FONT, scale, weight)[0][0]
        if width > limit:
            scale *= limit / width
    cv2.putText(img, s, (x, y), FONT, scale, color, weight, cv2.LINE_AA)


def canvas(enabled, automatic=False):
    img = np.empty((H, W, 3), np.uint8)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), BG, -1)
    for op, title, letter in KEYS:
        l, t, r, b = RECTS[op]
        if automatic and op == "start":
            title, letter = "AUTO MODE", "A"
        on = op in enabled
        fill = COLORS[op] if on else (59, 51, 43)
        fg = WHITE if on else (158, 149, 135)
        cv2.rectangle(img, (l, t), (r, b), fill, -1)
        cv2.rectangle(img, (l + 13, t + 14), (l + 57, b - 14), fg, 2, cv2.LINE_AA)
        label(img, l + 26, t + 46, letter, fg, 0.90)
        label(img, l + 73, t + 45, title, fg, 0.9, 217)
    return img


def message(mode, head, detail, foot):
    img = canvas(allowed({}, mode))
    label(img, 40, 225, "AS2     R6.48     /     " + mode.upper(), BLUE, 0.92, 1185)
    label(img, 40, 337, head, WHITE, 1.58, 1185, 3)
    label(img, 40, 425, detail, AMBER, 0.94, 1185)
    label(img, 40, 538, "Resize    - / +       Fit    0       Quit    Q / Esc", GRAY, 0.85, 1185)
    label(img, 36, 695, foot, BLUE, 0.8, 1190)
    return img


def speed(cmd):
    return " ".join(f"{v:+.2f}" for v in cmd) if cmd is not None else "waiting"


def near_view(hud, maps):
    # Robot x is forward (up), y is left. Grey marks subtracted occupancy.
    x0, y0 = 1135, 330
    cv2.rectangle(hud, (1011, 206), (1259, 454), (48, 39, 34), -1)
    if maps is None:
        label(hud, 1035, 337, "No local grid", GRAY, 0.79, 222)
        return
    a, b = maps
    from path6 import MID, RADIUS, CELL

    cv2.circle(hud, (x0, y0), round(96 * (RADIUS + 0.04)), (101, 149, 201), 2, cv2.LINE_AA)
    cv2.rectangle(hud, (x0 - 18, y0 - 35), (x0 + 18, y0 + 35), (125, 83, 51), -1)
    for grid, color in ((a & ~b, (151, 135, 119)), (b, (37, 155, 255))):
        i, j = (np.argwhere(grid) - MID).T
        ok = (abs(i) <= 25) & (abs(j) <= 25)
        for x, y in np.rint(np.stack([x0 - j[ok] * CELL * 96, y0 - i[ok] * CELL * 96], axis=1)).astype(
            np.int32
        ):
            cv2.rectangle(hud, (x - 2, y - 2), (x + 2, y + 2), color, -1)
    cv2.arrowedLine(hud, (x0, y0 + 17), (x0, y0 - 20), WHITE, 3, cv2.LINE_AA, tipLength=0.3)


def draw_aim(img, row):
    """A screen-space alignment mark only, independent of a stop or recovery."""
    ref = row["stability611"].get("path", {}).get("reference_deg")
    plan = row["follow6"]
    if (
        ref is None
        or row.get("target_id") is None
        or not np.isfinite(ref)
        or plan["why"] in ("SESSION_END", "PROCESS_STALE")
    ):
        return
    x0 = VIEW_W // 2
    # The reference is only used for centering hysteresis. Off centre,
    # follow the actual horizontal coordinate of the current detection.
    px = plan.get("error_px") or 0
    xt = x0 if ref == 0 else int(round(x0 - px * VIEW_W / 1920.0))
    xt = max(25, min(xt, VIEW_W - 26))
    p, q = (x0, VIEW_H - 12), (xt, VIEW_H - 142)
    for color, thickness in [((55, 50, 46), 5), ((212, 211, 207), 2)]:
        cv2.line(img, p, q, color, thickness, cv2.LINE_AA)
    cv2.circle(img, q, 6, BG, -1, cv2.LINE_AA)
    cv2.circle(img, q, 4, WHITE, -1, cv2.LINE_AA)


def draw(frame, people, row, status, mode, overlay=None, near_map=None):
    hud = canvas(allowed(status, mode), status.get("auto_enabled", False))
    img = hud[VIEW_TOP : VIEW_TOP + VIEW_H, :VIEW_W]
    interpolation = cv2.INTER_LINEAR if row.get("compact_display63") else cv2.INTER_AREA
    cv2.resize(frame, (VIEW_W, VIEW_H), dst=img, interpolation=interpolation)
    path = row.get("path", {})
    echo = path.get("echo", {})
    rgb = path.get("rgb", {})
    plan = row["follow6"]
    cmd = plan["cmd"]
    preview = "stability611" in row
    if preview:
        draw_aim(img, row)
    else:
        for y in range(0, VIEW_H, 20):
            cv2.line(img, (VIEW_W // 2, y), (VIEW_W // 2, y + 10), WHITE, 1, cv2.LINE_AA)
    if path.get("floor") and cmd[0] > 0 and not preview and "sweep17" not in row:
        _, uv = ground_path(path["floor"], np.arctan2(cmd[1], cmd[0]))
        if len(uv) >= 2:
            cv2.polylines(
                img,
                [np.rint(uv * VIEW_W / 1920.0).astype(np.int32)],
                False,
                (243, 214, 66),
                3,
                cv2.LINE_AA,
            )
    if overlay is not None:
        for points, color in zip(overlay, [(15, 132, 255), (255, 85, 218)]):
            for pixel in np.rint(points * (VIEW_W / 1920.0)).astype(np.int32):
                cv2.circle(img, tuple(pixel), 5, (33, 22, 14), -1, cv2.LINE_AA)
                cv2.circle(img, tuple(pixel), 4, color, -1, cv2.LINE_AA)
    for p in people:
        x, y, u, v = [round(i * VIEW_W / 1920.0) for i in p.box]
        selected = p.tid == row["target_id"]
        color = GREEN if selected else BLUE
        cv2.rectangle(img, (x, y), (u, v), color, 3 if selected else 2)
        tag = f"ID {p.tid}"
        tw = cv2.getTextSize(tag, FONT, 0.77, 2)[0][0] + 16
        tx = min(x, VIEW_W - tw - 1)
        ty = max(33, y)
        cv2.rectangle(img, (tx, ty - 33), (tx + tw, ty), BG, -1)
        label(img, tx + 7, ty - 8, tag, color, 0.77)
        if selected:
            center = ((x + u) // 2, (y + v) // 2)
            cv2.line(img, center, (VIEW_W // 2, center[1]), AMBER, 2)
            cv2.circle(img, center, 6, GREEN, -1, cv2.LINE_AA)
    if echo:

        def value(v):
            return f"{v:.2f}" if v is not None else "--"

        a, b = value(echo.get("before_m")), value(echo.get("after_m"))
        cv2.rectangle(img, (8, VIEW_H - 85), (364, VIEW_H - 9), BG, -1)
        preview = row.get("stability611", {})
        b = value(preview.get("near_m", echo.get("after_m")))
        label(
            img,
            18,
            VIEW_H - 54,
            f"Near  {a} -> {b} m",
            AMBER if preview.get("body", echo["after_blocked"]) else WHITE,
            0.81,
            336,
        )
        label(
            img,
            18,
            VIEW_H - 21,
            f"RGB floor ~{value(rgb.get('center_floor_start_m'))} m",
            BLUE,
            0.75,
            336,
        )
    p = row["follow6"]
    if "stability611" in row:
        cv2.rectangle(img, (VIEW_W - 327, VIEW_H - 85), (VIEW_W - 9, VIEW_H - 9), BG, -1)
        cx, cy = VIEW_W - 286, VIEW_H - 47
        cv2.circle(img, (cx, cy), 30, (93, 83, 69), 2, cv2.LINE_AA)
        label(img, VIEW_W - 237, VIEW_H - 55, "Grey   AIM", GRAY, 0.75, 212)
        if cmd[0] > 0:
            theta = np.arctan2(cmd[1], cmd[0])
            dx, dy = round(-19 * np.sin(theta)), round(-19 * np.cos(theta))
            cv2.arrowedLine(
                img, (cx - dx, cy - dy), (cx + dx, cy + dy), BLUE, 4, cv2.LINE_AA, tipLength=0.40
            )
            status_text = "PLAN  %+.1f deg" % np.degrees(np.arctan2(cmd[1], cmd[0]))
            color = BLUE
        elif cmd[2] != 0:
            status_text, color = "TURN ONLY", BLUE
        elif p["why"] in ("BODY_BLOCKED", "PATH_BLOCKED", "CLEAR_CHECK"):
            for xx in (cx - 8, cx + 8):
                cv2.line(img, (xx, cy - 13), (xx, cy + 13), AMBER, 6, cv2.LINE_AA)
            status_text, color = "HOLD   0 m/s", AMBER
        else:
            status_text, color = "PLAN   0 m/s", GRAY
        label(img, VIEW_W - 237, VIEW_H - 22, status_text, color, 0.8, 212)
    active = status.get("active", False)
    state = ("FOLLOW ON" if active else "LIVE / OFF") if mode == "follow" else "OBSERVE"
    why = status.get("why", "NO_FEEDBACK")
    if status.get("auto_task") and not active:
        state = "AUTO WAIT"
    if why == "STARTING":
        state = "START CHECK"
    if status.get("recovering"):
        state = "PAUSED / CHECK"
    if status.get("waiting35"):
        state = "AUTO RECHECK"
    if status.get("fault35"):
        state = "FAULT"
    if "preview66" in path:
        state = "PREVIEW ONLY"
        why = "NO MOTION"

    def info(y, value, color=WHITE, scale=0.84):
        label(hud, 1011, y, value, color, scale, 249)

    def rule(y):
        cv2.line(hud, (1011, y), (1261, y), (83, 72, 66), 1)

    if row["state"] == "INSPECT":
        info(129, "READ ONLY", BLUE, 0.92)
        info(171, p["why"], GREEN if p["why"] == "DIRECT" else AMBER, 0.93)
        near_view(hud, near_map)
        profile = echo.get("reference", "--")
        info(497, f"Model   {profile}", GREEN if profile == "C" else AMBER, 0.9)
        scores = echo.get("scores", {})
        for code, y in (("anchor", 536), ("low", 575)):
            value = f"{scores[code]:.3f}" if code in scores else "--"
            info(y, f"{code.title()}   {value}", WHITE, 0.85)
        rule(590)
        xy = echo.get("after_xy")
        info(621, f"XY {xy[0]:+.2f} {xy[1]:+.2f} m" if xy else "XY   --", WHITE, 0.70)
        info(654, f"Frame {row['seq']}    {row['rx_to_result_ms']:.0f} ms", GRAY, 0.72)
        label(hud, 16, 699, "Map    Grey  Removed       Orange  Occupied", WHITE, 0.82, 782)
        label(hud, 830, 699, "Q   Exit       - / +   Size       0   Fit", GRAY, 0.74, 430)
        return hud

    info(129, state, GREEN if active else AMBER, 0.98)
    info(165, why, WHITE)
    rule(184)
    info(218, f"{row['state']}   ID {row['target_id'] or '-'}", GREEN if row["target_id"] else BLUE)
    choice = row.get("selection67", {})
    if choice and row["state"] in ("ASKING", "RETRY_WAIT", "API_ERROR"):
        text = (f"Retry {choice['retry_in_s']:.1f}s" if "retry_in_s" in choice else
                f"Qwen  {choice['attempt']} / {choice['limit']}")
        info(250, text, AMBER, 0.80)
    elif row.get("seek43"):
        seek = row["seek43"]
        angle = seek.get("angle_deg")
        desc = seek["phase"] + (f"  {angle:+.0f} deg" if angle is not None else "")
        info(250,desc,AMBER,.70)
    elif row.get("selector") == "manual_preview":
        info(250, "MANUAL   " + row["identity_check"], GRAY, 0.72)
    else:
        info(250, row["identity_check"], GRAY, 0.72)
    distance = row.get("range_m")
    error = p.get("error_px")
    dist = "--" if distance is None else f"{distance:.2f}"
    px = "--" if error is None else f"{error:+.0f}"
    if p["goal"] < 1.5:
        from limits6 import NOSE_M

        text = "--" if p.get("gap_est_m") is None else f"{p['gap_est_m']:.2f}"
        info(294, f"Gap~ {text} / {p['goal'] - NOSE_M:.2f} m", WHITE, 0.86)
    else:
        info(294, f"{dist} / {p['goal']:.2f} m", WHITE, 1.0)
    bearing = row.get("bearing44")
    if bearing:
        delta = bearing["delta_deg"]
        info(329, f"{bearing['source']}  {px}px   {delta:+.1f} deg", BLUE if abs(delta) <= 9 else AMBER, .69)
    else:
        info(329, f"Offset   {px} px", BLUE, 0.80)
    rule(349)
    ended = status.get("why") in ("BRAKE_DONE", "BRAKE_INTERRUPTED")
    info(384, status["why"] if ended else p["why"], GREEN if p["valid"] and not ended else AMBER, 0.82)
    hit = row.get("sweep17", {}).get("hit_xy_m")
    if ended:
        info(416, status.get("trial_outcome") or "Q SAVE", AMBER, 0.74)
    elif hit and p["why"] == "TRAJECTORY_BLOCKED":
        info(416, f"X{hit[0]:+.2f} Y{hit[1]:+.2f} m", AMBER, 0.79)
    elif status.get("can_start"):
        info(416, f"F  START   {status.get('clear_count', 0)}/3", GREEN, 0.85)
    else:
        info(416, "HOLD" if p["why"] == "CLEAR_CHECK" else p["route"], GRAY, 0.74)
    if "stability611" in row:
        info(
            455,
            "PLAN  %+.1f deg" % np.degrees(np.arctan2(cmd[1], cmd[0])) if cmd[0] > 0 else "NO TRANSLATION",
            BLUE if cmd[0] > 0 else AMBER,
            0.74,
        )
    else:
        info(455, f"Mode {status.get('mode', '-')}    Gear {status.get('gear', '-')}", WHITE, 0.78)
    rule(475)
    info(508, "PLAN   x / y / yaw", BLUE, 0.71)
    info(540, speed(p["cmd"]), WHITE, 0.82)
    info(581, "SDK    x / y / yaw", BLUE, 0.71)
    info(613, speed(status.get("cmd")), WHITE, 0.82)
    rgb18 = row.get("rgb18")
    assoc = row.get("path", {}).get("assoc20", {})
    if assoc.get("result") == "DEPTH_CONFLICT":
        info(650, f"Pt {assoc['return_m']:.2f} / ID {assoc['target_m']:.2f}m", AMBER, 0.67)
    elif rgb18:
        txt = (
            "RGB NO PROJECTION"
            if rgb18["state"] == "OUTSIDE_PROJECTION"
            else f"RGB {rgb18['matched']}/{rgb18['projected']} mask"
        )
        info(650, txt, AMBER, 0.73)
    else:
        info(650, f"{row['rx_to_result_ms']:.0f} ms", GRAY, 0.73)
    note = status.get("ui_note", "") or status.get("notice", "")
    if status.get("fault35"):
        note = "Fault locked  |  Check stop and Q to exit"
    elif status.get("waiting35"):
        note = "Auto resume after checks   |   S cancel"
    elif why == "STARTING":
        note = (
            "AUTO" if status.get("auto_task") else "F received"
        ) + f"    |    Checking {status.get('clear_count', 0)}/3    |    S cancels"
    elif status.get("auto_enabled") and not note:
        note = (
            "AUTO: may move   |   S cancel"
            if status.get("auto_task")
            else "AUTO cancelled   |   R new task"
        )
    elif status.get("can_start") and not status.get("ui_note"):
        note = "Verify target and path, then F to start"
    elif hit and why == "TRAJECTORY_BLOCKED" and not note:
        note = "Blocked    |    XY from body centre, +X forward, +Y left"
    if not note:
        if choice.get("manual_available") and mode == "observe":
            if "retry_in_s" in choice:
                note = f"Retry in {choice['retry_in_s']:.1f}s    |    Press ID key to pick"
            else:
                note = "Press ID key (1-9) to pick    |    R for Qwen"
        elif row.get("state") == "RESELECT":
            note = "Target lost    |    Press R to reselect"
        elif mode == "observe":
            note = "Preview only    |    No motion commands"
        elif active:
            note = "Following    |    S or Space to stop"
        elif why == "READY":
            note = ("Auto follow ready   |   S to cancel" if status.get("auto_task") else "Check the green target, then press F")
        elif why == "NEED_LOW":
            note = ("Auto low gear pending   |   S to cancel"
                    if status.get("auto_low44") and status.get("auto_task")
                    else "Check surroundings before selecting low gear")
        else:
            note = f"{why}    |    {p['why']}"
    label(hud, 16, 699, note, AMBER if status.get("notice") else WHITE, 0.80, 772)
    label(hud, 830, 699, "R   Reselect       - / +   Size       0   Fit", GRAY, 0.73, 430)
    if mode == "follow" and row.get("operator23"):
        # Prominent instruction, never a second clickable region. Keep all original controls.
        title = row["operator23"]
        tint = (
            GREEN if title in ("F   START FOLLOW", "FOLLOW ON   /   S STOP", "HOLDING DISTANCE") else AMBER
        )
        cv2.rectangle(img, (10, 9), (434, 55), BG, -1)
        label(img, 21, 42, title, tint, 0.94, 400)
    return hud


class Window:
    def __init__(self, mode, handle, width=None):
        self.mode = mode
        self.pick = None
        self.handle = handle
        self.down = None
        self.seen = None
        self.allowed = allowed({}, mode)
        self.stale = False
        self.last_key = {}
        self.area = desktop()
        self.scale = qt_scale()
        self.last_size = None
        flags = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL
        cv2.namedWindow(TITLE, flags)
        cv2.setMouseCallback(TITLE, self.mouse)
        if mode == "test":
            img = message(
                mode,
                "OFFLINE BUTTON TEST",
                "Click a button or press its key. Q closes the test.",
                "No robot, camera or model connection.",
            )
        else:
            img = message(
                mode,
                "Waiting for RGB and LiDAR",
                "S stops following. Q closes this window.",
                "Check the selected person before starting.",
            )
        cv2.imshow(TITLE, img)
        self.resize(width)
        print(
            f"窗口 {self.last_size[0]} × {self.last_size[1]}，按钮在顶部。按 - 缩小，+ 放大，0 适配。",
            flush=True,
        )

    def resize(self, width=None):
        w, h, x, y = fit(self.area, width, self.scale)
        self.down = None
        cv2.resizeWindow(TITLE, w, h)
        try:
            cv2.moveWindow(TITLE, x, y)
        except cv2.error:
            pass
        self.last_size = (w, h)

    def invoke(self, op):
        if op in ("stop", "quit", "r"):
            self.down = None
            if self.mode != "test":
                self.allowed = {"stop", "quit"}
                self.seen = None
            self.handle(op, None)
        elif op in self.allowed:
            if self.mode == "test":
                self.handle(op, None)
            elif self.mode == "follow" and self.seen and 0 <= time.monotonic() - self.seen["t"] < FRAME_MAX:
                seen = self.seen
                self.seen = None
                self.down = None
                self.allowed = {"stop", "quit"}
                self.handle(op, seen)
            elif op in ("start", "low"):
                self.handle(op, None)
        elif op in ("start", "low"):
            self.handle(op, None)

    def mouse(self, event, x, y, flags, param):
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP):
            return
        hit = button_at(x, y)
        ref = self.seen or {}
        if event == cv2.EVENT_LBUTTONDOWN:
            self.down = None
            if hit in ("stop", "quit"):
                self.invoke(hit)
            elif hit in self.allowed and (self.mode == "test" or self.seen):
                self.down = (hit, ref.get("task"), ref.get("track"), time.monotonic())
            elif hit in ("start", "low"):
                self.handle(hit, None)
        else:
            prior = self.down
            self.down = None
            if (
                prior
                and hit in self.allowed
                and prior[:3] == (hit, ref.get("task"), ref.get("track"))
                and 0 <= time.monotonic() - prior[3] < 0.65
            ):
                self.invoke(hit)
            elif prior and prior[0] == hit and hit in ("start", "low"):
                self.handle(hit, None)

    def show(self, img, seen, status):
        self.seen = seen
        self.stale = False
        self.allowed = allowed(status, self.mode)
        if self.down and self.down[0] not in self.allowed:
            hit = self.down[0]
            self.down = None
            if hit in ("start", "low"):
                self.handle(hit, None)
        cv2.imshow(TITLE, img)

    def key(self, key):
        if key in (27, ord("Q"), ord("q")):
            self.invoke("quit")
        elif key in (32, ord("s"), ord("S")):
            self.invoke("stop")
        elif key in (ord("r"), ord("R")):
            self.invoke("r")
        elif key in (ord("l"), ord("L"), ord("f"), ord("F")):
            op = "low" if chr(key).lower() == "l" else "start"
            now = time.monotonic()
            last = self.last_key.get(op, -1e9)
            self.last_key[op] = now
            if now - last > 0.85:
                self.invoke(op)
        elif self.mode == "observe" and self.pick and ord("1") <= key <= ord("9"):
            self.pick(key - ord("0"))
        elif key == ord("0"):
            self.resize()
        elif key in (ord("-"), ord("_"), ord("+"), ord("=")):
            w = self.last_size[0]
            try:
                current = cv2.getWindowImageRect(TITLE)[2]
                if current >= 320:
                    w = current
            except (cv2.error, AttributeError):
                pass
            self.resize(max(320, w + (-128 if key in (45, 95) else 128)))

    def poll(self):
        key = cv2.waitKeyEx(1)
        if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            self.invoke("quit")
            return
        if key >= 0:
            self.key(key)
        if self.seen and not self.stale and time.monotonic() - self.seen["t"] > 0.30:
            self.down = self.seen = None
            self.stale = True
            self.allowed = {"stop", "quit"}
            cv2.imshow(
                TITLE,
                message(
                    self.mode,
                    "STALE DATA",
                    "Check stop status. Wait for fresh frames.",
                    "Verify target before restarting.   S cancel   /   Q quit",
                ),
            )


def ui_test(width=None):
    done = False
    count = 0

    def action(op, seen):
        nonlocal done, count
        if op == "quit":
            done = True
            return
        count += 1
        key = {"start": "F", "low": "L", "stop": "S", "r": "R"}[op]
        print("窗口测试", count, op, "未连接机器狗。", flush=True)
        cv2.imshow(
            TITLE,
            message(
                "test",
                "OFFLINE BUTTON TEST",
                f"{count}   |   {op.upper()}   [{key}]   received",
                "No robot, camera or model connection.",
            ),
        )

    win = Window("test", action, width)
    try:
        while not done:
            win.poll()
            time.sleep(0.008)
    finally:
        cv2.destroyAllWindows()
    return 0
