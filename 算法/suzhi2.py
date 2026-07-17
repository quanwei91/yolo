import cv2
import numpy as np
import mss
from ultralytics import YOLO
import time
import win32api, win32con, win32gui, win32process
import ctypes
from ctypes import wintypes
import os
import configparser
import math
import random

os.chdir(os.path.dirname(os.path.abspath(__file__)))

cfg = configparser.ConfigParser()
cfg.read("suzhi2.cfg", encoding="utf-8")

AIM_KEY = int(cfg.get("Aim", "key"), 0)
KEY_MODE = cfg.get("Aim", "key_mode")
LOCK_HEAD = cfg.getboolean("Aim", "lock_head")
PID_KP = cfg.getfloat("Aim", "kp")
PID_KI = cfg.getfloat("Aim", "ki")
PID_KD = cfg.getfloat("Aim", "kd")
MAX_OUTPUT = cfg.getint("Aim", "max_output")
VELOCITY_POWER = cfg.getfloat("Aim", "velocity_power", fallback=0.5)
SHOW_WINDOW = cfg.getboolean("Display", "show_window")
AIM_FOV = cfg.getint("Sensor", "fov")
FORCE_OFFSET_HEAD = cfg.getint("Sensor", "head_offset")
FORCE_OFFSET_BODY = cfg.getint("Sensor", "body_offset")
LOCK_STICKINESS = cfg.getint("Sensor", "sticky_range")
LOCK_TOLERANCE_FRAMES = cfg.getint("Sensor", "tolerance_frames")
AIM_OFFSET_X = cfg.getint("Sensor", "aim_offset_x", fallback=0)
CONF_THRESHOLD = cfg.getfloat("Sensor", "conf_threshold")
PRIORITIZE_CLOSEST = cfg.getboolean("Sensor", "prioritize_closest", fallback=True)
STAY_ON_TARGET = cfg.getboolean("Sensor", "stay_on_target")
# ========== 方向权重偏移 ==========
DW_ENABLED = cfg.getboolean("DirectionWeight", "enabled", fallback=True)
DW_WEIGHT = cfg.getfloat("DirectionWeight", "weight", fallback=30)
DW_DECAY = cfg.getfloat("DirectionWeight", "decay", fallback=0.85)
aim_dir_x = 0.0  # 瞄准方向 EMA X
aim_dir_y = 0.0  # 瞄准方向 EMA Y

RECOIL_STRENGTH = cfg.getint("Recoil", "recoil_strength")

RECOIL_STRENGTH = cfg.getint("Recoil", "recoil_strength")
RECOIL_ENABLED = cfg.getboolean("Recoil", "recoil_enabled")
RECOIL_HORIZONTAL = cfg.getint("Recoil", "recoil_horizontal")
RECOIL_HORIZONTAL_JITTER = cfg.getfloat("Recoil", "recoil_horizontal_jitter")
SMALL_RECOIL_ENABLED = cfg.getboolean("Recoil", "small_recoil_enabled", fallback=False)
SMALL_RECOIL_RATE = cfg.getfloat("Recoil", "small_recoil_rate", fallback=0)
SMALL_RECOIL_HORIZONTAL = cfg.getfloat("Recoil", "small_recoil_horizontal", fallback=0)
SMALL_RECOIL_JITTER = cfg.getfloat("Recoil", "small_recoil_jitter", fallback=0)
BEZIER_ENABLED = cfg.getboolean("Bezier", "bezier_enabled")
BEZIER_CURVE = cfg.getfloat("Bezier", "bezier_curve")
BEZIER_OVERSHOOT = cfg.getfloat("Bezier", "bezier_overshoot")
BEZIER_NOISE = cfg.getfloat("Bezier", "bezier_noise")
IMGSZ = cfg.getint("Sensor", "imgsz")
SCREEN_WIDTH = cfg.getint("Screen", "width")
SCREEN_HEIGHT = cfg.getint("Screen", "height")
GRAB_SIZE = cfg.getint("Screen", "grab_size")
CENTER = GRAB_SIZE // 2
WINDOW_TITLE = cfg.get("Window", "title", fallback="")

AUTOFIRE_ENABLED = cfg.getboolean("AutoFire", "enabled", fallback=True)
AUTOFIRE_KEY = int(cfg.get("AutoFire", "key", fallback="0x31"), 0)

MODEL_PATH = "runs/detect/delta_force_v4/weights/best.pt"
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "runs/detect/delta_force_v4/weights/1.onnx"

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except:
    ctypes.windll.user32.SetProcessDPIAware()

# ========== 罗技驱动初始化 ==========
from 罗技旧版调用 import 罗技驱动键鼠初始化

#PID 算法
class PID初始化:
    def __init__(self, 采样周期, kp, ki, kd, 最大调整值=100, 最小调整值=-100):
        self.采样周期 = 采样周期
        self.kp, self.ki, self.kd = kp, ki, kd
        self.积分和 = 0
        self.上次偏差 = 0
        self.当前偏差 = 0
        self.最大调整值 = 最大调整值
        self.最小调整值 = 最小调整值
        self.微分滤波系数 = 0.2
        self.上次微分项结果 = 0
        self.积分限幅值 = (
            abs(最大调整值 - 最小调整值) / (ki * 采样周期)
            if ki != 0 and 采样周期 != 0
            else 1000
        )

    def _PID核心计算(self, 目标值, 实际值):
        if self.采样周期 <= 0:
            raise ValueError("采样周期必须大于0！")
        self.当前偏差 = 目标值 - 实际值
        局_比例项P结果 = self.kp * self.当前偏差
        self.积分和 += self.当前偏差 * self.采样周期
        self.积分和 = max(min(self.积分和, self.积分限幅值), -self.积分限幅值)
        局_积分项I结果 = self.ki * self.积分和
        局_微分项原始值 = (self.当前偏差 - self.上次偏差) / self.采样周期
        self.上次微分项结果 = (
            self.微分滤波系数 * 局_微分项原始值
            + (1 - self.微分滤波系数) * self.上次微分项结果
        )
        局_微分项D结果 = self.kd * self.上次微分项结果
        局_PID结果 = 局_比例项P结果 + 局_积分项I结果 + 局_微分项D结果
        局_PID结果 = max(min(局_PID结果, self.最大调整值), self.最小调整值)
        self.上次偏差 = self.当前偏差
        return int(round(局_PID结果, 0))

    def PID算法_Position_Y(self, 目标Y, 识别区域高度除2):
        return self._PID核心计算(目标Y, 识别区域高度除2)

    def PID算法_Position_X(self, 目标X, 识别区域宽度除2):
        return self._PID核心计算(目标X, 识别区域宽度除2)


def pid_reset(pid):
    pid.积分和 = 0
    pid.上次偏差 = 0
    pid.当前偏差 = 0
    pid.上次微分项结果 = 0


def pid_reset_both(p):
    pid_reset(p[0])
    pid_reset(p[1])


# ========== 贝塞尔拟人化引擎 ==========
class BezierEngine:
    def __init__(self):
        self.session_frames = 0
        self.last_mx = 0
        self.last_my = 0
        self.session_dist = 0

    def reset(self):
        self.session_frames = 0
        self.last_mx = 0
        self.last_my = 0
        self.session_dist = 0

    def process(self, mx, my, tx, ty, center, curve_strength, overshoot, noise_level):
        if not BEZIER_ENABLED:
            return mx, my
        self.session_frames += 1
        dist_to_target = math.sqrt((tx - center) ** 2 + (ty - center) ** 2)
        if self.session_frames <= 1:
            self.session_dist = max(dist_to_target, 1)
        progress = 1.0 - min(dist_to_target / self.session_dist, 1.0)
        t = min(progress * 1.5, 1.0)
        ease_factor = 3 * t**2 - 2 * t**3
        velocity = 0.2 + 0.8 * ease_factor
        curve_angle = progress * math.pi
        perp_strength = math.sin(curve_angle) * curve_strength * 6
        if abs(mx) > 1 or abs(my) > 1:
            mag = math.sqrt(mx * mx + my * my) + 0.1
            perp_x = -my / mag * perp_strength
            perp_y = mx / mag * perp_strength
        else:
            perp_x, perp_y = 0, 0
        overshoot_mx = 0
        overshoot_my = 0
        if overshoot > 0 and dist_to_target < 40 and progress > 0.6:
            overshoot_phase = (progress - 0.6) / 0.3
            if overshoot_phase < 1.0:
                overshoot_pulse = math.sin(overshoot_phase * math.pi) * overshoot * 12
                overshoot_mx = mx * overshoot_pulse * 0.01
                overshoot_my = my * overshoot_pulse * 0.01
        noise_x = 0
        noise_y = 0
        if noise_level > 0:
            noise_x = random.gauss(0, noise_level * 4)
            noise_y = random.gauss(0, noise_level * 4)
            noise_scale = 0.3 + 0.7 * (1 - progress)
            noise_x *= noise_scale
            noise_y *= noise_scale
        hx = mx * velocity + perp_x + overshoot_mx + noise_x
        hy = my * velocity + perp_y + overshoot_my + noise_y
        return hx, hy


print("⚡ suzhiYOLO")
print(f"↔ 分辨率: {SCREEN_WIDTH}x{SCREEN_HEIGHT}")
print(f"⭐ 按键: VK=0x{AIM_KEY:02X} 模式={KEY_MODE}")
print(f"🏎 速度曲线: power={VELOCITY_POWER}  max_out={MAX_OUTPUT}")
print(f"🔫 压枪: {'ON' if RECOIL_ENABLED else 'OFF'} 强度={RECOIL_STRENGTH}px 水平={RECOIL_HORIZONTAL}±{RECOIL_HORIZONTAL_JITTER}px")
print(f"🌀 贝塞尔: {'ON' if BEZIER_ENABLED else 'OFF'} 曲线={BEZIER_CURVE} 过冲={BEZIER_OVERSHOOT} 噪声={BEZIER_NOISE}")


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
pid_x = PID初始化(0.016, PID_KP, PID_KI, PID_KD, MAX_OUTPUT, -MAX_OUTPUT)
pid_y = PID初始化(0.016, PID_KP, PID_KI, PID_KD, MAX_OUTPUT, -MAX_OUTPUT)
pid_both = (pid_x, pid_y)
sct = mss.mss()
monitor = {
    "top": cy - GRAB_SIZE // 2,
    "left": cx - GRAB_SIZE // 2,
    "width": GRAB_SIZE,
    "height": GRAB_SIZE,
}

# ====== Windows API 鼠标控制 (已注释, 改用 DD 驱动) ======
# PUL = ctypes.POINTER(ctypes.c_ulong)
# 
# class MOUSEINPUT(ctypes.Structure):
#     _fields_ = [
#         ("dx", wintypes.LONG), ("dy", wintypes.LONG),
#         ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
#         ("time", wintypes.DWORD), ("dwExtraInfo", PUL),
#     ]
# 
# class INPUT(ctypes.Structure):
#     _fields_ = [("type", wintypes.DWORD), ("mi", MOUSEINPUT)]

def move_mouse(x, y):
    """使用 罗技驱动 移动鼠标 (相对移动)"""
    if x == 0 and y == 0:
        return
    lj_driver.相对移动(int(x), int(y))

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
last_holding_state = False
game_hwnd = window_info[0] if window_info else None

# 查找游戏进程 PID
if game_hwnd:
    _, game_pid = win32process.GetWindowThreadProcessId(game_hwnd)
    print(f'Game PID: {game_pid}')
    try:
        h = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, game_pid)
        if h:
            buf = ctypes.create_unicode_buffer(260)
            ctypes.windll.psapi.GetModuleBaseNameW(h, None, buf, 260)
            ctypes.windll.kernel32.CloseHandle(h)
            print(f'  Process: "{buf.value}"')
    except:
        pass

# 初始化罗技驱动 (传入游戏窗口句柄)
print("Load Logitech Driver! (lj.dll)")
lj_driver = 罗技驱动键鼠初始化(句柄=game_hwnd or 0)
print(f"Logitech Driver OK  (PID: {os.getpid()})")

window_refresh_counter = 0

bezier = BezierEngine()
prev_has_target = False

# 小压枪: 每秒压枪定时器
small_recoil_accum = 0.0

# 自动开火
auto_fire_active = True
auto_fire_prev_key_state = False
is_firing = False

# 移动目标预判
prev_target_pos = None    # 上一帧目标位置 (tx, ty)
PREDICT_FACTOR = 0.50     # 预判系数: 目标位移的 50% 加到鼠标输出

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
                    # 锁 只处理头部目标, 应用X偏移和压枪预补偿
                    bcx += AIM_OFFSET_X
                    recoil_comp = RECOIL_STRENGTH if RECOIL_ENABLED else 0
                    bcy = int(y1 + bh * 0.00) + FORCE_OFFSET_HEAD - recoil_comp
                else:
                    # 不锁 身体和头部都瞄准, 不做额外补偿
                    if cls == 0:
                        bcy = int(y1 + bh * 120.0) + FORCE_OFFSET_BODY
                    else:
                        bcy = int(y1 + bh * 0.50) + FORCE_OFFSET_HEAD
                if SHOW_WINDOW:
                    cv2.rectangle(img, (x1, y1), (x2, y2),
                                  (0, 0, 255) if cls == 0 else (0, 255, 255), 2)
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
                bezier.reset()
            holding = kd
            last_holding_state = kd
        else:
            if kd and not prev_key_state:
                aim_active = not aim_active
                if aim_active:
                    last_lock_pos = None
                    last_lock_frame_idx = 0
                    bezier.reset()
            prev_key_state = kd
            holding = aim_active

        # ========== 自动开火: 按数字键 1 切换 ON/OFF ==========
        afk = key_pressed(AUTOFIRE_KEY)
        if afk and not auto_fire_prev_key_state:
            auto_fire_active = not auto_fire_active
            print(f"[AutoFire] {'ON' if auto_fire_active else 'OFF'}")
        auto_fire_prev_key_state = afk

        if PRIORITIZE_CLOSEST and targets:
            # 优先锁定绝对准星最近目标: 无视 sticky, 直接选离屏幕中心最近的目标
            # 方向权重偏移: 瞄准方向上的目标额外减距离, 优先锁定
            if DW_ENABLED and (abs(aim_dir_x) > 0.5 or abs(aim_dir_y) > 0.5):
                def weighted_key(t):
                    d, x, y = t
                    dx_norm = (x - CENTER) / max(d, 1)
                    dy_norm = (y - CENTER) / max(d, 1)
                    dir_dot = dx_norm * aim_dir_x + dy_norm * aim_dir_y
                    return d - dir_dot * DW_WEIGHT
                targets.sort(key=weighted_key)
            else:
                targets.sort(key=lambda x: x[0])
            _, tx, ty = targets[0]
            ttype = "BODY"
        else:
            # 原始逻辑: sticky 粘性锁定 + 丢帧容忍
            fs = frame_count - last_lock_frame_idx
            sticky = (
                holding
                and last_lock_pos is not None
                and (STAY_ON_TARGET or fs < LOCK_TOLERANCE_FRAMES)
            )
            if sticky:
                # 粘性锁定: 优先找跟上次锁定位置相近的目标(同一目标)
                cand = [
                    t for t in targets
                    if np.sqrt((t[1] - last_lock_pos[0]) ** 2 + (t[2] - last_lock_pos[1]) ** 2)
                    < LOCK_STICKINESS
                ]
                if cand:
                    # 同一目标还在 → 保持锁定,不会跳到其他目标
                    cand.sort(key=lambda t: np.sqrt(
                        (t[1] - last_lock_pos[0]) ** 2 + (t[2] - last_lock_pos[1]) ** 2))
                    _, tx, ty = cand[0]
                    ttype = "LOCKED"
                else:
                    # 当前目标消失 → 等待,不切换其他目标
                    ttype = "WAITING"
                    pid_reset_both(pid_both)
            elif targets:
                # 无先前锁定 → 找最近目标
                targets.sort(key=lambda x: x[0])
                _, tx, ty = targets[0]
                ttype = "BODY"

        has_target_now = tx is not None and holding
        if has_target_now and not prev_has_target:
            bezier.reset()
        prev_has_target = has_target_now

# ========== 自动开火: 锁定时按下右键,目标丢失或关闭时松开 ==========
        if has_target_now and auto_fire_active and not is_firing:
            lj_driver.鼠标右键按下()  # 右键按下
            is_firing = True
        elif (not has_target_now or not auto_fire_active) and is_firing:
            lj_driver.鼠标右键抬起()  # 右键松开
            is_firing = False

        # ========== 小压枪: 独立检测鼠标左键按住,每秒下压 ==========
        if SMALL_RECOIL_ENABLED:
            dt = time.time() - t_start
            if key_pressed(0x01):  # 鼠标左键按住
                small_recoil_accum += dt
                if small_recoil_accum >= 0.1:
                    small_recoil_accum -= 0.1
                    h_jitter = random.uniform(-SMALL_RECOIL_JITTER, SMALL_RECOIL_JITTER) if SMALL_RECOIL_JITTER > 0 else 0
                    move_mouse(SMALL_RECOIL_HORIZONTAL + h_jitter, SMALL_RECOIL_RATE)
            else:
                small_recoil_accum = 0.0

        if tx is not None and holding:
            if SHOW_WINDOW:
                cv2.line(img, (CENTER, CENTER), (tx, ty), (0, 215, 255), 1)
            if ttype != "WAITING":
                last_lock_pos = (tx, ty)
                last_lock_frame_idx = frame_count
            pid_x.采样周期 = time.time() - t_start + 0.00001
            pid_y.采样周期 = pid_x.采样周期
            mx = pid_x.PID算法_Position_X(tx, CENTER)
            my = pid_y.PID算法_Position_Y(ty, CENTER)

            # ======= 距离加权动态速度曲线 =======
            # 远处: 高速度(快速锁上), 近处: 平滑减速(防止乱飞)
            dist_to_target = math.sqrt((tx - CENTER) ** 2 + (ty - CENTER) ** 2)
            normalized = min(dist_to_target / (CENTER * 0.7), 1.0)
            speed_factor = normalized ** VELOCITY_POWER
            dynamic_limit = max(MAX_OUTPUT * max(speed_factor, 0.05), 2)
            mx = max(-dynamic_limit, min(dynamic_limit, mx))
            my = max(-dynamic_limit, min(dynamic_limit, my))

            # 贝塞尔
            mx, my = bezier.process(
                mx, my, tx, ty, CENTER,
                BEZIER_CURVE, BEZIER_OVERSHOOT, BEZIER_NOISE
            )

            # 进阶压枪算法
            if RECOIL_ENABLED:
                my += RECOIL_STRENGTH
                h_jitter = random.uniform(-RECOIL_HORIZONTAL_JITTER, RECOIL_HORIZONTAL_JITTER)
                mx += RECOIL_HORIZONTAL + h_jitter

            # ========== 移动目标预判补偿 ==========
            # 根据目标在两帧之间的位移趋势, 将一部分趋势加到鼠标输出
            # 让准星"提前追"而不是"跟在后面"
            if prev_target_pos is not None:
                predict_dx = (tx - prev_target_pos[0]) * PREDICT_FACTOR
                predict_dy = (ty - prev_target_pos[1]) * PREDICT_FACTOR
                # 限幅防止过大抖动
                predict_dx = max(-15, min(15, predict_dx))
                predict_dy = max(-15, min(15, predict_dy))
                mx += predict_dx
                my += predict_dy
            prev_target_pos = (tx, ty)

            if abs(tx - CENTER) < 1 and abs(ty - CENTER) < 1:
                mx, my = 0, 0
                if RECOIL_ENABLED:
                    h_jitter = random.uniform(-RECOIL_HORIZONTAL_JITTER, RECOIL_HORIZONTAL_JITTER)
                    my = RECOIL_STRENGTH
                    mx = RECOIL_HORIZONTAL + h_jitter
            move_mouse(mx, my)
            # 更新瞄准方向 EMA (用于下一帧方向权重偏移)
            if abs(mx) > 0 or abs(my) > 0:
                aim_dir_x = DW_DECAY * aim_dir_x + (1 - DW_DECAY) * mx
                aim_dir_y = DW_DECAY * aim_dir_y + (1 - DW_DECAY) * my
                # 归一化方向向量
                mag = math.sqrt(aim_dir_x**2 + aim_dir_y**2)
                if mag > 0:
                    aim_dir_x /= mag
                    aim_dir_y /= mag


        elif ttype == "WAITING" and holding:
            pass

        else:
            pid_reset_both(pid_both)
            last_lock_pos = None
            last_lock_frame_idx = 0
            bezier.reset()
            prev_target_pos = None  # 目标丢失, 清除预判轨迹
            aim_dir_x = 0.0  # 目标丢失, 清除方向
            aim_dir_y = 0.0

        if SHOW_WINDOW:
            fps = 1 / (time.time() - t_start + 0.00001)
            ct = (
                (0, 215, 255) if ttype == "LOCKED"
                else ((0, 0, 255) if ttype == "WAITING" else (0, 255, 0))
            )
            ac = (0, 255, 0) if aim_active else (0, 0, 255)
            fc = (0, 255, 0) if auto_fire_active else (0, 0, 255)
            cv2.putText(img, f"FPS:{fps:.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(img, f"AIM:{'ON' if aim_active else 'OFF'}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ac, 2)
            cv2.putText(img, f"FIRE:{'ON' if auto_fire_active else 'OFF'}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, fc, 2)
            cv2.putText(img, f"LOCK:{ttype}", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ct, 2)
            if last_lock_pos and frame_count - last_lock_frame_idx < LOCK_TOLERANCE_FRAMES:
                cv2.circle(img, (int(last_lock_pos[0]), int(last_lock_pos[1])), 5, (255, 0, 255), 2)
            cv2.putText(img, "suzhi/* 开发", (10, GRAB_SIZE - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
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
