import cv2
import numpy as np
import mss
from ultralytics import YOLO
import time
import win32api, win32con, win32gui
import ctypes
from ctypes import wintypes
import os
import configparser

os.chdir(os.path.dirname(os.path.abspath(__file__)))

cfg = configparser.ConfigParser()
cfg.read("suzhi.cfg", encoding="utf-8")

AIM_KEY = int(cfg.get("Aim", "key"), 0)
KEY_MODE = cfg.get("Aim", "key_mode")
LOCK_HEAD = cfg.getboolean("Aim", "lock_head")
PID_KP = cfg.getfloat("Aim", "kp")
PID_KI = cfg.getfloat("Aim", "ki")
PID_KD = cfg.getfloat("Aim", "kd")
MAX_OUTPUT = cfg.getint("Aim", "max_output")
SHOW_WINDOW = cfg.getboolean("Display", "show_window")
AIM_FOV = cfg.getint("Sensor", "fov")
FORCE_OFFSET_HEAD = cfg.getint("Sensor", "head_offset")
FORCE_OFFSET_BODY = cfg.getint("Sensor", "body_offset")
LOCK_STICKINESS = cfg.getint("Sensor", "sticky_range")
LOCK_TOLERANCE_FRAMES = cfg.getint("Sensor", "tolerance_frames")
CONF_THRESHOLD = cfg.getfloat("Sensor", "conf_threshold")
IMGSZ = cfg.getint("Sensor", "imgsz")
SCREEN_WIDTH = cfg.getint("Screen", "width")
SCREEN_HEIGHT = cfg.getint("Screen", "height")
GRAB_SIZE = cfg.getint("Screen", "grab_size")
CENTER = GRAB_SIZE // 2
WINDOW_TITLE = cfg.get("Window", "title", fallback="")

MODEL_PATH = "runs/detect/delta_force_v4/weights/best.pt"
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "runs/detect/delta_force_v4/weights/best.onnx"

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except:
    ctypes.windll.user32.SetProcessDPIAware()


class PIDController:
    def __init__(self, kp, ki, kd, max_output=30):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_output = max_output
        self.prev_error_x = 0
        self.prev_error_y = 0
        self.prev_time = time.time()

    def compute(self, tx, ty, cx, cy):
        t = time.time()
        dt = t - self.prev_time
        if dt <= 0:
            return 0, 0
        ex = tx - cx
        ey = ty - cy
        ox = self.kp * ex
        oy = self.kp * ey
        self.prev_error_x = ex
        self.prev_error_y = ey
        self.prev_time = t
        ox = max(-self.max_output, min(self.max_output, ox))
        oy = max(-self.max_output, min(self.max_output, oy))
        return ox, oy

    def reset(self):
        self.prev_time = time.time()
        self.prev_error_x = 0
        self.prev_error_y = 0


print("⚡ suzhiYOLO")
print(f"↔ 分辨率: {SCREEN_WIDTH}x{SCREEN_HEIGHT}")
print(f"⭐ 按键: VK=0x{AIM_KEY:02X} 模式={KEY_MODE}")


def find_game_window():
    if not WINDOW_TITLE:
        return None
    hwnd = win32gui.FindWindow(None, WINDOW_TITLE)
    if not hwnd:
        found = []

        def enum_cb(h, _):
            if WINDOW_TITLE.lower() in win32gui.GetWindowText(h).lower():
                found.append(h)

        win32gui.EnumWindows(enum_cb, None)
        if found:
            hwnd = found[0]
    if hwnd:
        left, top = win32gui.ClientToScreen(hwnd, (0, 0))
        w, h = win32gui.GetClientRect(hwnd)[2:]
        return hwnd, left, top, w, h
    return None


window_info = find_game_window()
if window_info:
    _, win_left, win_top, win_w, win_h = window_info
    cx, cy = win_left + win_w // 2, win_top + win_h // 2
    print(f'🏠 窗口: "{WINDOW_TITLE}" @ {win_left},{win_top} {win_w}x{win_h}')
else:
    cx, cy = SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2
    if WINDOW_TITLE:
        print(f'⚠ 未找到窗口 "{WINDOW_TITLE}", 使用屏幕中心')

model = YOLO(MODEL_PATH, task="detect")
pid = PIDController(PID_KP, PID_KI, PID_KD, MAX_OUTPUT)
sct = mss.mss()
monitor = {
    "top": cy - GRAB_SIZE // 2,
    "left": cx - GRAB_SIZE // 2,
    "width": GRAB_SIZE,
    "height": GRAB_SIZE,
}

PUL = ctypes.POINTER(ctypes.c_ulong)


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", PUL),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("mi", MOUSEINPUT)]


def move_mouse(x, y):
    if x == 0 and y == 0:
        return
    inp = INPUT(
        type=0,
        mi=MOUSEINPUT(
            dx=int(x),
            dy=int(y),
            mouseData=0,
            dwFlags=win32con.MOUSEEVENTF_MOVE,
            time=0,
            dwExtraInfo=None,
        ),
    )
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))


def key_pressed(k):
    return win32api.GetAsyncKeyState(k) < 0


window_name = "suzhiYOLO"
if SHOW_WINDOW:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 480, 480)
    cv2.moveWindow(window_name, (SCREEN_WIDTH - 480) // 2, (SCREEN_HEIGHT - 480) // 2)

last_lock_pos = None
last_lock_frame_idx = 0
frame_count = 0
aim_active = False
prev_key_state = False
game_hwnd = window_info[0] if window_info else None
window_refresh_counter = 0

while True:
    try:
        t_start = time.time()
        frame_count += 1

        window_refresh_counter += 1
        if window_refresh_counter % 60 == 0 and WINDOW_TITLE:
            wi = find_game_window()
            if wi:
                game_hwnd, win_left, win_top, win_w, win_h = wi
                nc_x, nc_y = win_left + win_w // 2, win_top + win_h // 2
                if nc_x != cx or nc_y != cy:
                    cx, cy = nc_x, nc_y
                    monitor["top"] = cy - GRAB_SIZE // 2
                    monitor["left"] = cx - GRAB_SIZE // 2
            elif game_hwnd is not None:
                game_hwnd = None
                cx, cy = SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2
                monitor["top"] = cy - GRAB_SIZE // 2
                monitor["left"] = cx - GRAB_SIZE // 2

        img = np.ascontiguousarray(np.array(sct.grab(monitor))[:, :, :3])
        if SHOW_WINDOW:
            cv2.line(img, (CENTER, 0), (CENTER, GRAB_SIZE), (0, 255, 0), 1)
            cv2.line(img, (0, CENTER), (GRAB_SIZE, CENTER), (0, 255, 0), 1)
            cv2.circle(img, (CENTER, CENTER), AIM_FOV, (255, 255, 255), 1)

        results = model.predict(
            img, imgsz=IMGSZ, conf=CONF_THRESHOLD, verbose=False, half=False
        )
        targets = []

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if LOCK_HEAD and cls != 1:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                bcx = (x1 + x2) // 2
                bh = y2 - y1
                bcy = (
                    int(y1 + bh * 0.15) + FORCE_OFFSET_BODY
                    if cls == 0
                    else int(y1 + bh * 0.5) + FORCE_OFFSET_HEAD
                )
                if SHOW_WINDOW:
                    cv2.rectangle(
                        img,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255) if cls == 0 else (0, 255, 255),
                        2,
                    )
                    cv2.circle(img, (bcx, bcy), 3, (0, 0, 255), -1)
                d = np.sqrt((bcx - CENTER) ** 2 + (bcy - CENTER) ** 2)
                if d < AIM_FOV:
                    targets.append((d, bcx, bcy))

        tx, ty, ttype = None, None, "NONE"
        kd = key_pressed(AIM_KEY)
        if KEY_MODE == "hold":
            holding = kd
        else:
            if kd and not prev_key_state:
                aim_active = not aim_active
            prev_key_state = kd
            holding = aim_active

        fs = frame_count - last_lock_frame_idx
        sticky = holding and last_lock_pos is not None and fs < LOCK_TOLERANCE_FRAMES
        if sticky:
            cand = [
                t
                for t in targets
                if np.sqrt(
                    (t[1] - last_lock_pos[0]) ** 2 + (t[2] - last_lock_pos[1]) ** 2
                )
                < LOCK_STICKINESS
            ]
            if cand:
                cand.sort(
                    key=lambda t: np.sqrt(
                        (t[1] - last_lock_pos[0]) ** 2 + (t[2] - last_lock_pos[1]) ** 2
                    )
                )
                _, tx, ty = cand[0]
                ttype = "LOCKED"
            else:
                ttype = "WAITING"
        elif targets:
            targets.sort(key=lambda x: x[0])
            _, tx, ty = targets[0]
            ttype = "BODY"

        if tx is not None and holding:
            if SHOW_WINDOW:
                cv2.line(img, (CENTER, CENTER), (tx, ty), (0, 215, 255), 1)
            last_lock_pos = (tx, ty)
            last_lock_frame_idx = frame_count
            mx, my = pid.compute(tx, ty, CENTER, CENTER)
            if abs(tx - CENTER) < 2 and abs(ty - CENTER) < 2:
                mx, my = 0, 0
            move_mouse(mx, my)
        elif ttype == "WAITING" and holding:
            pid.prev_time = time.time()
        else:
            pid.reset()
            last_lock_pos = None
            last_lock_frame_idx = 0

        if SHOW_WINDOW:
            fps = 1 / (time.time() - t_start + 0.00001)
            ct = (
                (0, 215, 255)
                if ttype == "LOCKED"
                else ((0, 0, 255) if ttype == "WAITING" else (0, 255, 0))
            )
            ac = (0, 255, 0) if aim_active else (0, 0, 255)
            cv2.putText(
                img,
                f"FPS:{fps:.0f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                img,
                f"AIM:{'ON' if aim_active else 'OFF'}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                ac,
                2,
            )
            cv2.putText(
                img, f"LOCK:{ttype}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ct, 2
            )
            if (
                last_lock_pos
                and frame_count - last_lock_frame_idx < LOCK_TOLERANCE_FRAMES
            ):
                cv2.circle(
                    img,
                    (int(last_lock_pos[0]), int(last_lock_pos[1])),
                    5,
                    (255, 0, 255),
                    2,
                )
            cv2.putText(
                img,
                "q=quit",
                (10, GRAB_SIZE - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )
            cv2.imshow(window_name, img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        elif win32api.GetAsyncKeyState(win32con.VK_END) < 0:
            break

    except Exception as e:
        print(f"[FATAL] {e}")
        import traceback

        traceback.print_exc()
        input("\n按 Enter 退出...")
        break

cv2.destroyAllWindows()
