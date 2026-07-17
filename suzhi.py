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
import math
import random

os.chdir(os.path.dirname(os.path.abspath(__file__)))

cfg = configparser.ConfigParser()
cfg.read("suzhi.cfg", encoding="utf-8")

AIM_KEY = int(cfg.get("Aim", "key"), 0)
KEY_MODE = cfg.get("Aim", "key_mode")
LOCK_HEAD = cfg.getboolean("Aim", "lock_head")
CONF_THRESHOLD = cfg.getfloat("Aim", "conf_threshold")
AIM_OFFSET_X = cfg.getint("Aim", "aim_offset_x", fallback=0)

# Predictor 参数
PREDICTION_TIME = cfg.getfloat("Predictor", "prediction_time", fallback=80)  # ms
EMA_ALPHA = cfg.getfloat("Predictor", "ema_alpha", fallback=0.30)
MAX_LEAD = cfg.getfloat("Predictor", "max_lead", fallback=30)

# Controller 参数
SENSITIVITY = cfg.getfloat("Controller", "sensitivity", fallback=1.5)
DEADZONE = cfg.getfloat("Controller", "deadzone", fallback=1.0)
REVERSE_SUPPRESS = cfg.getfloat("Controller", "reverse_suppress", fallback=0.50)
JITTER_THRESHOLD = cfg.getfloat("Controller", "jitter_threshold", fallback=2.0)
Y_MULTIPLIER = cfg.getfloat("Controller", "y_multiplier", fallback=1.5)
MAX_OUTPUT = cfg.getint("Controller", "max_output", fallback=30)

SHOW_WINDOW = cfg.getboolean("Display", "show_window")
AIM_FOV = cfg.getint("Sensor", "fov")
FORCE_OFFSET_HEAD = cfg.getint("Sensor", "head_offset")
FORCE_OFFSET_BODY = cfg.getint("Sensor", "body_offset")
LOCK_STICKINESS = cfg.getint("Sensor", "sticky_range")
LOCK_TOLERANCE_FRAMES = cfg.getint("Sensor", "tolerance_frames")
PRIORITIZE_CLOSEST = cfg.getboolean("Sensor", "prioritize_closest", fallback=True)
STAY_ON_TARGET = cfg.getboolean("Sensor", "stay_on_target")
IMGSZ = cfg.getint("Sensor", "imgsz")
SCREEN_WIDTH = cfg.getint("Screen", "width")
SCREEN_HEIGHT = cfg.getint("Screen", "height")
GRAB_SIZE = cfg.getint("Screen", "grab_size")
CENTER = GRAB_SIZE // 2
WINDOW_TITLE = cfg.get("Window", "title", fallback="")

RECOIL_STRENGTH = cfg.getint("Recoil", "recoil_strength")
RECOIL_ENABLED = cfg.getboolean("Recoil", "recoil_enabled")
RECOIL_HORIZONTAL = cfg.getint("Recoil", "recoil_horizontal")
RECOIL_HORIZONTAL_JITTER = cfg.getfloat("Recoil", "recoil_horizontal_jitter")
SMALL_RECOIL_ENABLED = cfg.getboolean("Recoil", "small_recoil_enabled", fallback=False)
SMALL_RECOIL_RATE = cfg.getfloat("Recoil", "small_recoil_rate", fallback=0)
SMALL_RECOIL_HORIZONTAL = cfg.getfloat("Recoil", "small_recoil_horizontal", fallback=0)
SMALL_RECOIL_JITTER = cfg.getfloat("Recoil", "small_recoil_jitter", fallback=0)

AUTOFIRE_ENABLED = cfg.getboolean("AutoFire", "enabled", fallback=True)
AUTOFIRE_KEY = int(cfg.get("AutoFire", "key", fallback="0x31"), 0)

MODEL_PATH = "../klbq/runs/detect/KLBQ/weights/best.pt"

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except:
    ctypes.windll.user32.SetProcessDPIAware()

# ========== DD 驱动初始化 ==========
dll_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "dd实列",
    "1.simple",
    "dd63330.dll",
)
print(f"Load DD! ({dll_path})")
dd_dll = ctypes.windll.LoadLibrary(dll_path)
time.sleep(2)
st = dd_dll.DD_btn(0)
if st == 1:
    print("DD OK")
else:
    print("DD Error")
    exit(101)


#  RealtimePredictor: 目标位移预测 + 自移动补偿 + EMA 平滑 + lead


class RealtimePredictor:
    def __init__(self, prediction_time_ms=80, ema_alpha=0.30, max_lead_px=30):
        self.prediction_time = prediction_time_ms / 1000.0  # 转秒
        self.alpha = ema_alpha
        self.max_lead = max_lead_px

        self.prev_target = None  # 上一帧目标位置 (x, y)
        self.vel_x = 0.0  # EMA 平滑后的 X 速度 (px/s)
        self.vel_y = 0.0  # EMA 平滑后的 Y 速度 (px/s)
        self.last_time = None  # 上一帧时间戳

    def reset(self):
        self.prev_target = None
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.last_time = None

    def predict(self, target_x, target_y, mouse_dx, mouse_dy, dt):
        """
        target_x, target_y: 当前帧目标位置 (像素坐标)
        mouse_dx, mouse_dy: 本帧我们移动了多少鼠标 (DD_movR 的输出)
        dt: 距上一帧的秒数
        返回: (predict_x, predict_y) 预测后的瞄准点
        """
        if self.prev_target is None:
            # 第一帧, 无法预测, 直接返回当前目标
            self.prev_target = (target_x, target_y)
            self.last_time = time.time()
            return target_x, target_y

        # 1. 计算目标观测位移
        obs_dx = target_x - self.prev_target[0]
        obs_dy = target_y - self.prev_target[1]

        # 2. 扣除自己鼠标移动造成的漂移
        actual_dx = obs_dx + mouse_dx
        actual_dy = obs_dy + mouse_dy

        # 3. 计算瞬时速度, EMA 平滑
        instant_vx = actual_dx / dt if dt > 0 else 0
        instant_vy = actual_dy / dt if dt > 0 else 0
        self.vel_x = self.alpha * instant_vx + (1 - self.alpha) * self.vel_x
        self.vel_y = self.alpha * instant_vy + (1 - self.alpha) * self.vel_y

        # 4. 生成 lead 预测量
        lead_x = self.vel_x * self.prediction_time
        lead_y = self.vel_y * self.prediction_time

        # 限幅
        lead_x = max(-self.max_lead, min(self.max_lead, lead_x))
        lead_y = max(-self.max_lead, min(self.max_lead, lead_y))

        predict_x = target_x + lead_x
        predict_y = target_y + lead_y

        # 记录状态
        self.prev_target = (target_x, target_y)
        self.last_time = time.time()

        return predict_x, predict_y


#  AimController: 像素误差 → 鼠标增量 (带死区/反向抑制/抖动抑制/小数进位)


class AimController:
    def __init__(
        self,
        sensitivity=1.5,
        deadzone=1.0,
        reverse_suppress=0.50,
        jitter_threshold=2.0,
        max_output=30,
        y_multiplier=1.5,
    ):
        self.sensitivity = sensitivity  # 像素/鼠标count
        self.y_multiplier = y_multiplier  # Y 轴独立倍率
        self.deadzone = deadzone  # 死区阈值(像素)
        self.reverse_suppress = reverse_suppress  # 反向抑制系数 [0,1]
        self.jitter_threshold = jitter_threshold  # 抖动抑制阈值
        self.max_output = max_output

        # 小数进位累积器
        self.carry_x = 0.0
        self.carry_y = 0.0

        # 上一帧方向 (用于反向抑制)
        self.last_dir_x = 0
        self.last_dir_y = 0

        # 1-count 抖动检测
        self.last_dx = 0
        self.last_dy = 0
        self.jitter_count = 0

    def reset(self):
        self.carry_x = 0.0
        self.carry_y = 0.0
        self.last_dir_x = 0
        self.last_dir_y = 0
        self.last_dx = 0
        self.last_dy = 0
        self.jitter_count = 0

    def compute(self, error_x, error_y):
        dist = math.sqrt(error_x**2 + error_y**2)

        # ---- 1. 死区判断 ----
        if dist < self.deadzone or (abs(error_x) < 1 and abs(error_y) < 1):
            self.carry_x = 0
            self.carry_y = 0
            return 0, 0

        # ---- 2. 像素误差 → 鼠标增量 (Y 轴独立倍率) ----
        raw_dx = error_x / self.sensitivity
        raw_dy = error_y / self.sensitivity * self.y_multiplier

        # ---- 3. 近点反向修正抑制 ----
        # 如果当前方向和上一帧方向相反, 说明在目标附近震荡
        curr_dir_x = 1 if raw_dx > 0 else (-1 if raw_dx < 0 else 0)
        curr_dir_y = 1 if raw_dy > 0 else (-1 if raw_dy < 0 else 0)
        if dist < 15:  # 只在近点做反向抑制
            if curr_dir_x != 0 and curr_dir_x == -self.last_dir_x:
                raw_dx *= 1.0 - self.reverse_suppress
            if curr_dir_y != 0 and curr_dir_y == -self.last_dir_y:
                raw_dy *= 1.0 - self.reverse_suppress
        self.last_dir_x = curr_dir_x
        self.last_dir_y = curr_dir_y

        # ---- 4. 加小数进位累积 ----
        self.carry_x += raw_dx
        self.carry_y += raw_dy
        int_dx = int(round(self.carry_x, 0))
        int_dy = int(round(self.carry_y, 0))
        self.carry_x -= int_dx
        self.carry_y -= int_dy

        # ---- 5. 高 DPI 1-count 抖动抑制 ----
        # 如果输出在 +1/-1 之间来回跳, 说明在抖, 压住它
        if abs(int_dx) == 1 and abs(self.last_dx) == 1 and int_dx == -self.last_dx:
            self.jitter_count += 1
        elif abs(int_dy) == 1 and abs(self.last_dy) == 1 and int_dy == -self.last_dy:
            self.jitter_count += 1
        else:
            self.jitter_count = max(0, self.jitter_count - 1)

        if self.jitter_count >= 3:
            # 连续 3 次反方向 1-count → 抑制输出
            int_dx = 0
            int_dy = 0
            self.jitter_count = 0

        self.last_dx = int_dx
        self.last_dy = int_dy

        # ---- 6. 整体限幅 ----
        int_dx = max(-self.max_output, min(self.max_output, int_dx))
        int_dy = max(-self.max_output, min(self.max_output, int_dy))

        return int_dx, int_dy


#  工具函数


def move_mouse(x, y):
    if x == 0 and y == 0:
        return
    dd_dll.DD_movR(int(x), int(y))


def key_pressed(k):
    return win32api.GetAsyncKeyState(k) < 0


#  初始化

print("⚡ suzhiYOLO (Predictor + AimController)")
print(f"↔ 分辨率: {SCREEN_WIDTH}x{SCREEN_HEIGHT}")
print(f"⭐ 按键: VK=0x{AIM_KEY:02X} 模式={KEY_MODE}")
print(
    f"🔮 Predictor: pred_time={PREDICTION_TIME}ms  ema={EMA_ALPHA}  max_lead={MAX_LEAD}"
)
print(f"🎯 Controller: sens={SENSITIVITY}  deadzone={DEADZONE}  max_out={MAX_OUTPUT}")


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
predictor = RealtimePredictor(PREDICTION_TIME, EMA_ALPHA, MAX_LEAD)
controller = AimController(
    SENSITIVITY, DEADZONE, REVERSE_SUPPRESS, JITTER_THRESHOLD, MAX_OUTPUT, Y_MULTIPLIER
)

sct = mss.mss()
monitor = {
    "top": cy - GRAB_SIZE // 2,
    "left": cx - GRAB_SIZE // 2,
    "width": GRAB_SIZE,
    "height": GRAB_SIZE,
}

# ====== Windows API 鼠标控制 (已注释, 改用 DD 驱动) ======
# PUL = ctypes.POINTER(ctypes.c_ulong)
# class MOUSEINPUT(ctypes.Structure):
#     _fields_ = [
#         ("dx", wintypes.LONG), ("dy", wintypes.LONG),
#         ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
#         ("time", wintypes.DWORD), ("dwExtraInfo", PUL),
#     ]
# class INPUT(ctypes.Structure):
#     _fields_ = [("type", wintypes.DWORD), ("mi", MOUSEINPUT)]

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
last_holding_state = False
game_hwnd = window_info[0] if window_info else None
window_refresh_counter = 0
prev_has_target = False

# 小压枪
small_recoil_accum = 0.0

# 自动开火
auto_fire_active = True
auto_fire_prev_key_state = False
is_firing = False

# 本帧鼠标移动量 (用于 Predictor 自移动补偿)
last_mouse_dx = 0
last_mouse_dy = 0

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
                if LOCK_HEAD:
                    bcx += AIM_OFFSET_X
                    recoil_comp = RECOIL_STRENGTH if RECOIL_ENABLED else 0
                    bcy = int(y1 + bh * 0.00) + FORCE_OFFSET_HEAD - recoil_comp
                else:
                    if cls == 0:
                        bcy = int(y1 + bh * 120.0) + FORCE_OFFSET_BODY
                    else:
                        bcy = int(y1 + bh * 0.50) + FORCE_OFFSET_HEAD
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
            if kd and not last_holding_state:
                last_lock_pos = None
                last_lock_frame_idx = 0
            holding = kd
            last_holding_state = kd
        else:
            if kd and not prev_key_state:
                aim_active = not aim_active
                if aim_active:
                    last_lock_pos = None
                    last_lock_frame_idx = 0
            prev_key_state = kd
            holding = aim_active

        # ========== 自动开火 ==========
        afk = key_pressed(AUTOFIRE_KEY)
        if afk and not auto_fire_prev_key_state:
            auto_fire_active = not auto_fire_active
            print(f"[AutoFire] {'ON' if auto_fire_active else 'OFF'}")
        auto_fire_prev_key_state = afk

        if PRIORITIZE_CLOSEST and targets:
            targets.sort(key=lambda x: x[0])
            _, tx, ty = targets[0]
            ttype = "BODY"
        else:
            fs = frame_count - last_lock_frame_idx
            sticky = (
                holding
                and last_lock_pos is not None
                and (STAY_ON_TARGET or fs < LOCK_TOLERANCE_FRAMES)
            )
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
                            (t[1] - last_lock_pos[0]) ** 2
                            + (t[2] - last_lock_pos[1]) ** 2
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

        has_target_now = tx is not None and holding
        if has_target_now and not prev_has_target:
            predictor.reset()
            controller.reset()
        prev_has_target = has_target_now

        # ========== 自动开火 ==========
        if has_target_now and auto_fire_active and not is_firing:
            dd_dll.DD_btn(1)
            is_firing = True
        elif (not has_target_now or not auto_fire_active) and is_firing:
            dd_dll.DD_btn(2)
            is_firing = False

        # ========== 小压枪 ==========
        if SMALL_RECOIL_ENABLED:
            dt_small = time.time() - t_start
            if key_pressed(0x01):
                small_recoil_accum += dt_small
                if small_recoil_accum >= 0.1:
                    small_recoil_accum -= 0.1
                    h_jitter = (
                        random.uniform(-SMALL_RECOIL_JITTER, SMALL_RECOIL_JITTER)
                        if SMALL_RECOIL_JITTER > 0
                        else 0
                    )
                    move_mouse(SMALL_RECOIL_HORIZONTAL + h_jitter, SMALL_RECOIL_RATE)
            else:
                small_recoil_accum = 0.0

        # ========== 核心瞄准: Predictor → AimController ==========
        if tx is not None and holding:
            if SHOW_WINDOW:
                cv2.line(img, (CENTER, CENTER), (tx, ty), (0, 215, 255), 1)
            if ttype != "WAITING":
                last_lock_pos = (tx, ty)
                last_lock_frame_idx = frame_count

            dt = time.time() - t_start + 0.00001

            # 1. 预测器: 根据目标运动趋势 + 自移动补偿 + lead
            aim_x, aim_y = predictor.predict(tx, ty, last_mouse_dx, last_mouse_dy, dt)

            # 2. 计算像素误差(瞄准点→屏幕中心)
            error_x = aim_x - CENTER
            error_y = aim_y - CENTER

            # 3. 控制器: 误差 → 鼠标增量
            dx, dy = controller.compute(error_x, error_y)

            # 4. 压枪叠加
            if RECOIL_ENABLED:
                dy += RECOIL_STRENGTH
                h_jitter = random.uniform(
                    -RECOIL_HORIZONTAL_JITTER, RECOIL_HORIZONTAL_JITTER
                )
                dx += RECOIL_HORIZONTAL + h_jitter

            # 5. 输出
            move_mouse(dx, dy)
            last_mouse_dx = dx
            last_mouse_dy = dy

        elif ttype == "WAITING" and holding:
            pass

        else:
            last_lock_pos = None
            last_lock_frame_idx = 0
            predictor.reset()
            controller.reset()
            last_mouse_dx = 0
            last_mouse_dy = 0

        if SHOW_WINDOW:
            fps = 1 / (time.time() - t_start + 0.00001)
            ct = (
                (0, 215, 255)
                if ttype == "LOCKED"
                else ((0, 0, 255) if ttype == "WAITING" else (0, 255, 0))
            )
            ac = (0, 255, 0) if aim_active else (0, 0, 255)
            fc = (0, 255, 0) if auto_fire_active else (0, 0, 255)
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
                img,
                f"FIRE:{'ON' if auto_fire_active else 'OFF'}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                fc,
                2,
            )
            cv2.putText(
                img, f"LOCK:{ttype}", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ct, 2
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
                "suzhi/* 开发",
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
