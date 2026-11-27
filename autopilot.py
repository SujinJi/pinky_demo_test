#!/usr/bin/env python3
"""
핑키 드론 자율 비행 (노트북용)

휴대폰 카메라 → 드론 마커(ArUco)로 위치·높이 측정 → 높이·위치 제어 → BLE로 드론에 조종 신호

실행 (노트북, ~/pinky_demo_test 폴더):
    source ~/venv_demo/bin/activate
    python autopilot.py --dry                     # ① 드론 없이(BLE 안 보냄) 손으로 들고 시험
    python autopilot.py                           # ② 기본 코스: 이륙 → 가운데 → 제자리 복귀 → 착륙
    python autopilot.py --goto 60 120             # ③ (60,120) 지점으로 출동 → 5초 대기 → 복귀 → 착륙
    python autopilot.py --course "91,90,3;140,60,3"   # 여러 지점을 차례로 (x,y,머무는 초)

    화면: 크롬에서 http://localhost:8000
    키:   T 이륙(코스 시작)   L 착륙   스페이스 즉시 정지(모터 끔)   ↑/↓ 목표 높이 ±10cm   Esc 끝내기

드론 놓는 법: 이륙 전 드론의 "앞"이 --front 방향(기본: 먼 벽 쪽)을 보게 바닥에 놓으세요.

좌표: common.py 캘 기준 (cm). (0,0) = 마커 10 쪽 모서리, 화면에서 x는 왼쪽으로, y는 카메라 쪽으로 커짐.
"""
import argparse
import asyncio
import csv
import curses
import math
import struct
import threading
import time

import cv2
import numpy as np

import common as C

# ======================= 설정 (필요하면 여기만 바꾸세요) =======================
H_TARGET = 50.0        # 기본 비행 높이 (cm, 마커 높이 기준). 칸막이(31.5cm)보다 높게
H_SOFT_MAX = 150.0     # 이 높이를 넘으면 스로틀을 강제로 낮춤
H_HARD_MAX = 170.0     # 이 높이를 넘으면 즉시 착륙 (최대 높이)
THR_START = 140        # 이륙 램프 시작 스로틀 (아직 안 뜨는 값, --start-thr로 변경)
THR_RAMP = 12.0        # 이륙할 때 스로틀을 초당 이만큼 올림
THR_MAX = 205          # 절대 넘지 않는 스로틀 (0~250)
LIFTOFF_DH = 5.0       # 바닥보다 이만큼(cm) 올라가면 "떴다"고 판단
ARRIVE_R = 15.0        # 목표에서 이 거리(cm) 안이면 도착
ARRIVE_S = 1.0         # 도착 범위 안에 이만큼(초) 머물면 도착 확정
GEOFENCE = 8.0         # 벽에서 이 거리(cm)보다 가까워지면 착륙
LOST_S = 0.7           # 마커가 이 시간(초) 안 보이면 착륙

# 높이 제어 (스로틀 단위 / cm)
ALT_KP, ALT_KI, ALT_KD = 0.45, 0.20, 0.25
ALT_I_LIM = 30.0
# 위치 제어: 목표까지 거리 → 원하는 속도(최대 V_MAX) → 속도 오차로 기울기 (100us ≈ 3°)
V_MAX = 25.0           # 최대 이동 속도 cm/s (천천히)
POS_KV = 0.8           # 거리 1cm당 원하는 속도 (1/s)
VEL_K = 4.0            # 속도 오차 1cm/s당 기울기 us
VEL_KI = 1.5           # 꾸준히 흐르는 것(무게 쏠림)을 잡는 적분
POS_I_LIM = 80.0
TILT_MAX = 150         # 최대 기울기 us (≈ 4.5°)
TILT_MIN_H = 25.0      # 이 높이 아래에서는 수평 이동 안 함

SEND_HZ = 25
CHAR_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
# 이륙 전 드론 "앞" 방향 → (앞 벡터, 오른쪽 벡터) 바닥 좌표
FRONTS = {
    "far":   ((0.0, -1.0), (-1.0, 0.0)),   # 먼 벽(화면 위) 쪽
    "near":  ((0.0, 1.0), (1.0, 0.0)),     # 카메라(화면 아래) 쪽
    "left":  ((1.0, 0.0), (0.0, -1.0)),    # 화면 왼쪽
    "right": ((-1.0, 0.0), (0.0, 1.0)),    # 화면 오른쪽
}
# ===============================================================================


def msp_frame(cmd, payload):
    chk = len(payload) ^ cmd
    for b in payload:
        chk ^= b
    return b"$M<" + bytes([len(payload), cmd]) + payload + bytes([chk])


def raw_rc(roll, pitch, yaw, thr_units):
    thr_us = int(round(1000 + max(0.0, min(250.0, thr_units)) * 4))
    vals = [max(1000, min(2000, int(v))) for v in (roll, pitch, yaw, thr_us)]
    return msp_frame(200, struct.pack("<4H", *vals))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ------------------------------------------------------------------ 카메라 + 위치
class Tracker:
    """카메라 스레드: 새 영상마다 드론 마커를 찾아 (x, y, h, yaw)를 갱신하고 브라우저로 보냄."""

    def __init__(self, calib):
        self.calib = calib
        self.K = calib["K"]
        self.R = calib["R_cam2floor"]
        self.t = calib["t_cam2floor"]
        self.Hinv = np.linalg.inv(calib["H_img2floor"])
        self.obj = C.marker_object_points(C.DRONE_MARKER_SIZE)
        self.lock = threading.Lock()
        self.pose = None            # (x, y, h, yaw, t)
        self.vel = (0.0, 0.0, 0.0)  # (vx, vy, vh) cm/s
        self.fps = 0.0
        self.overlay = {}           # 제어 쪽에서 넣는 그림 정보
        self.boxes = []             # 탐지기가 넣는 상자 [(x1,y1,x2,y2,글자,색)]
        self.last_frame = None      # 탐지기용 원본 영상
        self.frame_seq = 0
        self.stream = C.Streamer()
        if isinstance(C.CAM_INDEX, str):
            self.cap = cv2.VideoCapture(C.CAM_INDEX)
        else:
            self.cap = C.open_camera()
        threading.Thread(target=self._run, daemon=True).start()

    def floor_px(self, x, y):
        p = self.Hinv @ np.array([x, y, 1.0])
        return int(p[0] / p[2]), int(p[1] / p[2])

    def _run(self):
        n, t0 = 0, time.time()
        while True:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.2)
                if isinstance(C.CAM_INDEX, str):
                    self.cap.release()
                    self.cap = cv2.VideoCapture(C.CAM_INDEX)
                continue
            now = time.monotonic()
            self.last_frame = frame.copy()
            self.frame_seq += 1
            n += 1
            if n % 20 == 0:
                self.fps = 20 / max(1e-3, time.time() - t0)
                t0 = time.time()
            found = C.detect_markers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            c = found.get(C.DRONE_MARKER_ID)
            if c is not None:
                ok, rvec, tvec = cv2.solvePnP(self.obj, c, self.K, np.zeros(5),
                                              flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    p = self.R @ tvec.flatten() + self.t
                    Rm, _ = cv2.Rodrigues(rvec)
                    ax = self.R @ Rm[:, 0]
                    yaw = math.atan2(ax[1], ax[0])
                    with self.lock:
                        if self.pose is not None:
                            dt = now - self.pose[4]
                            if 0.005 < dt < 0.5:
                                raw = ((p[0] - self.pose[0]) / dt, (p[1] - self.pose[1]) / dt,
                                       (p[2] - self.pose[2]) / dt)
                                a = 0.45
                                self.vel = tuple(a * r + (1 - a) * v for r, v in zip(raw, self.vel))
                        self.pose = (float(p[0]), float(p[1]), float(p[2]), yaw, now)
                    cv2.polylines(frame, [c.astype(int)], True, (255, 0, 255), 3)
            self._draw(frame)
            self.stream.update(frame, scale=0.5)

    def _draw(self, frame):
        C.draw_arena(frame, self.calib)
        for x1, y1, x2, y2, label, col in list(self.boxes):
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)
            C.put(frame, label, (int(x1), max(20, int(y1) - 10)), col, 0.8)
        ov = dict(self.overlay)
        for i, (x, y, _) in enumerate(ov.get("course", [])):
            u, v = self.floor_px(x, y)
            cv2.circle(frame, (u, v), 14, (0, 200, 255), 2)
            C.put(frame, str(i + 1), (u + 16, v), (0, 200, 255), 0.7)
        if ov.get("home"):
            u, v = self.floor_px(*ov["home"])
            cv2.drawMarker(frame, (u, v), (0, 255, 0), cv2.MARKER_SQUARE, 26, 2)
            C.put(frame, "HOME", (u + 16, v + 20), (0, 255, 0), 0.7)
        if ov.get("target"):
            u, v = self.floor_px(*ov["target"])
            cv2.drawMarker(frame, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
            C.put(frame, f"R={ARRIVE_R:.0f}", (u + 20, v - 20), (0, 0, 255), 0.6)
        with self.lock:
            pose = self.pose
        if pose and time.monotonic() - pose[4] < LOST_S:
            x, y, h = pose[:3]
            u, v = self.floor_px(x, y)
            cv2.circle(frame, (u, v), 8, (255, 0, 255), -1)
            C.put(frame, f"x={x:.0f} y={y:.0f} h={h:.0f}", (u + 15, v + 30), (255, 0, 255), 0.8)
        else:
            C.put(frame, "DRONE MARKER LOST", (30, 140), (0, 0, 255), 1.0)
        C.put(frame, f"{ov.get('state', '')}  {self.fps:.0f}fps", (30, 60), (255, 255, 255), 1.1)
        if ov.get("line2"):
            C.put(frame, ov["line2"], (30, 100), (255, 255, 0), 0.8)
        if ov.get("alert"):
            C.put(frame, ov["alert"], (30, 180), (0, 0, 255), 1.3)

    def get(self):
        with self.lock:
            if self.pose is None:
                return None, None, 1e9
            return self.pose, self.vel, time.monotonic() - self.pose[4]


# ------------------------------------------------------------------ 비행 제어
class Pilot:
    def __init__(self, args, tracker):
        self.a = args
        self.trk = tracker
        self.state = "WAIT"            # WAIT TAKEOFF FLY LAND DONE KILL
        self.msg = "드론을 바닥에 놓고 T를 누르면 이륙해요"
        self.h_target = args.height
        self.thr = 0.0
        self.hover = None              # 뜬 순간 스로틀로 추정한 호버 스로틀
        self.alt_i = 0.0
        self.pos_i = [0.0, 0.0]
        self.h_ground = None
        self.home = None
        self.yaw0 = None
        self.course = list(args.course_pts)
        self.wp = 0
        self.arrive_t = None
        self.hold_until = None
        self.land_t = None
        self.t_state = time.monotonic()
        self.roll = self.pitch = 1500
        self.last_dist = None
        self.land_xy = None
        self.land_t = self.land_h0 = 0.0

    def set_state(self, s, msg):
        self.state, self.msg, self.t_state = s, msg, time.monotonic()

    def key(self, k):
        if k == ord(" "):
            self.thr, self.state = 0.0, "KILL"
            self.msg = "!! 즉시 정지 (모터 끔). Esc로 끝내거나 다시 놓고 T"
        elif k in (ord("t"), ord("T")) and self.state in ("WAIT", "KILL", "DONE"):
            pose, _, age = self.trk.get()
            if pose is None or age > LOST_S:
                self.msg = "드론 마커가 안 보여요. 카메라 화면을 확인하세요"
                return
            self.h_ground, self.home, self.yaw0 = pose[2], (pose[0], pose[1]), pose[3]
            self.wp, self.arrive_t, self.hold_until = 0, None, None
            self.alt_i, self.pos_i, self.hover = 0.0, [0.0, 0.0], None
            self.thr = self.a.start_thr
            self.set_state("TAKEOFF", "이륙 중... (스로틀을 천천히 올려요)")
        elif k in (ord("l"), ord("L")) and self.state in ("TAKEOFF", "FLY"):
            self.start_land("키보드 L")
        elif k == curses.KEY_UP:
            self.h_target = clamp(self.h_target + 10, 30, H_SOFT_MAX - 20)
        elif k == curses.KEY_DOWN:
            self.h_target = clamp(self.h_target - 10, 30, H_SOFT_MAX - 20)

    def start_land(self, why):
        self.land_t = time.monotonic()
        pose, _, _ = self.trk.get()
        self.land_h0 = min(self.h_target, pose[2]) if pose is not None else self.h_target
        self.land_xy = (pose[0], pose[1]) if pose is not None else None
        self.set_state("LAND", f"착륙 중 ({why})")

    def body_axes(self, yaw):
        f0, r0 = FRONTS[self.a.front]
        d = yaw - self.yaw0
        c, s = math.cos(d), math.sin(d)
        f = (c * f0[0] - s * f0[1], s * f0[0] + c * f0[1])
        r = (c * r0[0] - s * r0[1], s * r0[0] + c * r0[1])
        return f, r

    def current_target(self):
        if self.wp < len(self.course):
            return self.course[self.wp][:2]
        return self.home

    def step(self, dt):
        """25Hz. 반환: (roll, pitch, yaw, thr)"""
        pose, vel, age = self.trk.get()
        seen = pose is not None and age < LOST_S
        now = time.monotonic()
        roll = pitch = 1500

        if self.state in ("WAIT", "DONE", "KILL"):
            self.thr = 0.0

        elif self.state == "TAKEOFF":
            if not seen:
                self.start_land("마커 안 보임")
            else:
                self.thr = min(self.thr + THR_RAMP * dt, self.a.max_thr)
                if pose[2] > self.h_ground + LIFTOFF_DH or (pose[2] > self.h_ground + 2.5 and vel[2] > 10):
                    self.hover = self.thr - 10
                    self.set_state("FLY", f"떴어요! (호버 스로틀 추정 {self.hover:.0f})")
                elif self.thr >= self.a.max_thr and now - self.t_state > 20:
                    self.start_land(f"최대 스로틀 {self.a.max_thr}에서도 안 떠요 (배터리 확인)")

        elif self.state in ("FLY", "LAND"):
            if not seen:
                # 마커를 잃음 → 천천히 내려옴 (열린 제어)
                if self.state != "LAND":
                    self.start_land("마커 안 보임")
                base = (self.hover or self.a.start_thr) - 18
                tl = now - self.land_t
                self.thr = base if tl < 1.5 else max(0.0, base * (1 - (tl - 1.5) / 1.2))
                if self.thr <= 0:
                    self.set_state("DONE", "착륙(마커 없음) 완료")
            elif self.hover is None:          # 뜨기 전에 착륙 요청 → 그냥 끔
                self.thr = 0.0
                self.set_state("DONE", self.msg + " → 모터 끔")
            else:
                x, y, h, yaw, _ = pose
                vx, vy, vh = vel
                # ---- 안전 ----
                if h > H_HARD_MAX and self.state != "LAND":
                    self.start_land(f"최대 높이 {H_HARD_MAX:.0f}cm 초과")
                if self.state == "FLY" and not (GEOFENCE <= x <= C.ARENA_W - GEOFENCE
                                                and GEOFENCE <= y <= C.ARENA_H - GEOFENCE):
                    self.start_land("벽에 너무 가까움")

                # ---- 목표 높이 ----
                if self.state == "LAND":
                    tl = now - self.land_t
                    h_tgt = max(self.h_ground, self.land_h0 - 15.0 * tl)
                else:
                    h_tgt = self.h_target

                # ---- 높이 제어 ----
                e_h = h_tgt - h
                self.alt_i = clamp(self.alt_i + ALT_KI * e_h * dt, -ALT_I_LIM, ALT_I_LIM)
                thr = self.hover + ALT_KP * e_h + self.alt_i - ALT_KD * vh
                if h > H_SOFT_MAX:
                    thr = min(thr, self.hover - 12)
                if h > H_HARD_MAX:
                    thr = min(thr, self.hover - 25)
                self.thr = clamp(thr, 0, self.a.max_thr)

                if self.state == "LAND" and h < self.h_ground + 6:
                    self.thr = 0.0
                    self.set_state("DONE", "착륙 완료")

                # ---- 코스 진행 ----
                if self.state == "FLY":
                    tgt = self.current_target()
                    dist = math.hypot(tgt[0] - x, tgt[1] - y)
                    self.last_dist = dist
                    if self.hold_until is not None:
                        if now >= self.hold_until:
                            self.hold_until, self.arrive_t = None, None
                            self.wp += 1
                            self.msg = (f"다음 지점 {self.wp + 1}로 이동" if self.wp < len(self.course)
                                        else "제자리(HOME)로 복귀")
                    elif dist < ARRIVE_R:
                        self.arrive_t = self.arrive_t or now
                        if now - self.arrive_t >= ARRIVE_S:
                            if self.wp < len(self.course):
                                hold = self.course[self.wp][2]
                                self.hold_until = now + hold
                                self.msg = f"지점 {self.wp + 1} 도착! {hold:.0f}초 대기"
                                print(f"ARRIVED {self.wp + 1} {tgt[0]:.0f} {tgt[1]:.0f}", flush=True)
                            else:
                                self.start_land("HOME 도착")
                    else:
                        self.arrive_t = None

                # ---- 위치 제어 ----
                if h > TILT_MIN_H and self.state in ("FLY", "LAND"):
                    if self.state == "FLY":
                        tgt = self.current_target()
                    else:
                        tgt = self.land_xy or (x, y)
                    ex, ey = tgt[0] - x, tgt[1] - y
                    f, r = self.body_axes(yaw)
                    e_f, e_r = ex * f[0] + ey * f[1], ex * r[0] + ey * r[1]
                    v_f, v_r = vx * f[0] + vy * f[1], vx * r[0] + vy * r[1]
                    d = math.hypot(e_f, e_r)
                    sp = min(V_MAX, POS_KV * d)
                    vd_f, vd_r = (e_f / d * sp, e_r / d * sp) if d > 1e-6 else (0.0, 0.0)
                    ev_f, ev_r = vd_f - v_f, vd_r - v_r
                    self.pos_i[0] = clamp(self.pos_i[0] + VEL_KI * ev_f * dt, -POS_I_LIM, POS_I_LIM)
                    self.pos_i[1] = clamp(self.pos_i[1] + VEL_KI * ev_r * dt, -POS_I_LIM, POS_I_LIM)
                    p_cmd = VEL_K * ev_f + self.pos_i[0]
                    r_cmd = VEL_K * ev_r + self.pos_i[1]
                    pitch = 1500 + int(clamp(p_cmd, -TILT_MAX, TILT_MAX))
                    roll = 1500 + int(clamp(r_cmd, -TILT_MAX, TILT_MAX))

        if self.thr < 10:
            roll = pitch = 1500
        self.roll, self.pitch = roll, pitch
        # 화면용
        self.trk.overlay = {
            "alert": self.trk.overlay.get("alert"),
            "course": self.course, "home": self.home,
            "target": self.current_target() if self.state == "FLY" else None,
            "state": self.state,
            "line2": f"thr {self.thr:.0f}  h_target {self.h_target:.0f}cm  " + self.msg_ascii(),
        }
        return roll, pitch, 1500, self.thr

    def msg_ascii(self):
        return {"WAIT": "press T", "TAKEOFF": "ramping", "FLY": f"wp {self.wp + 1}",
                "LAND": "landing", "DONE": "landed", "KILL": "KILLED"}.get(self.state, "")


# ------------------------------------------------------------------ 메인
async def run(stdscr, args):
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.keypad(True)

    def show(lines):
        stdscr.erase()
        for i, s in enumerate(lines):
            try:
                stdscr.addstr(i, 0, s)
            except curses.error:
                pass
        stdscr.refresh()

    show(["카메라 연결 중..."])
    calib = C.load_calib()
    trk = Tracker(calib)
    pilot = Pilot(args, trk)
    log = open(time.strftime("flight_%m%d_%H%M%S.csv"), "w", newline="")
    wr = csv.writer(log)
    wr.writerow(["t", "state", "x", "y", "h", "yaw_deg", "vx", "vy", "vh", "thr", "roll", "pitch", "h_target"])

    client = None
    disconnected = asyncio.Event()
    if not args.dry:
        from bleak import BleakClient, BleakScanner
        show([f"드론 찾는 중... ('{args.name}'로 시작하는 BLE 기기)", "드론 배터리를 연결해 두세요. Esc: 끝내기"])
        dev = await BleakScanner.find_device_by_filter(
            lambda d, ad: (d.name or ad.local_name or "").startswith(args.name), timeout=10.0)
        if dev is None:
            show(["드론을 찾지 못했어요. 배터리·블루투스를 확인하세요. 아무 키나 누르면 끝나요."])
            stdscr.nodelay(False)
            stdscr.getch()
            return
        for i in range(5):
            client = BleakClient(dev.address, disconnected_callback=lambda c: disconnected.set(), timeout=15.0)
            try:
                show([f"드론 {dev.name}에 연결 중... ({i + 1}/5)"])
                await client.connect()
                break
            except Exception as e:  # noqa: BLE001
                show([f"연결 실패: {e}", "다시 시도해요..."])
                client = None
                await asyncio.sleep(1.5)
        if client is None:
            show(["연결 실패. 드론 배터리를 뺐다 꽂고 다시 실행하세요. 아무 키나 누르면 끝나요."])
            stdscr.nodelay(False)
            stdscr.getch()
            return

    period = 1.0 / SEND_HZ
    t_prev = time.monotonic()
    t_start = t_prev
    quit_req = False
    sent = 0
    try:
        while True:
            t0 = time.monotonic()
            dt = t0 - t_prev
            t_prev = t0
            while True:
                k = stdscr.getch()
                if k == -1:
                    break
                if k == 27:
                    quit_req = True
                    if pilot.state in ("TAKEOFF", "FLY"):
                        pilot.start_land("Esc")
                else:
                    pilot.key(k)
            if quit_req and pilot.state in ("WAIT", "DONE", "KILL"):
                break

            roll, pitch, yaw, thr = pilot.step(dt)

            if client is not None:
                if disconnected.is_set():
                    pilot.thr, pilot.state = 0.0, "KILL"
                    pilot.msg = "!! BLE 연결 끊김 → 드론이 스스로 모터를 꺼요. Esc로 끝내고 다시 실행"
                else:
                    try:
                        await client.write_gatt_char(CHAR_UUID, raw_rc(roll, pitch, yaw, thr), response=False)
                        sent += 1
                    except Exception as e:  # noqa: BLE001
                        pilot.msg = f"!! 보내기 실패: {e}"

            pose, vel, age = trk.get()
            seen = pose is not None and age < LOST_S
            if seen:
                wr.writerow([f"{t0 - t_start:.3f}", pilot.state, f"{pose[0]:.1f}", f"{pose[1]:.1f}",
                             f"{pose[2]:.1f}", f"{math.degrees(pose[3]):.1f}", f"{vel[0]:.1f}",
                             f"{vel[1]:.1f}", f"{vel[2]:.1f}", f"{thr:.1f}", roll, pitch, f"{pilot.h_target:.0f}"])
            pos = (f"x {pose[0]:6.1f}  y {pose[1]:6.1f}  h {pose[2]:6.1f} cm" if seen
                   else "드론 마커 안 보임")
            dirs = []
            if pitch > 1500: dirs.append("앞")
            if pitch < 1500: dirs.append("뒤")
            if roll < 1500: dirs.append("왼쪽")
            if roll > 1500: dirs.append("오른쪽")
            tgt = pilot.current_target() if pilot.state == "FLY" else None
            show([
                f"[{'시험 모드: BLE 안 보냄' if args.dry else '실제 비행'}]  상태: {pilot.state}"
                f"   카메라 {trk.fps:.0f}fps   보낸 신호 {sent}",
                "",
                f"드론     {pos}",
                f"목표     " + (f"({tgt[0]:.0f}, {tgt[1]:.0f})  남은 거리 {pilot.last_dist or 0:.0f}cm"
                               if tgt else "-") + f"   목표 높이 {pilot.h_target:.0f}cm",
                f"스로틀   {thr:5.1f} / 최대 {args.max_thr}" +
                (f"   (호버 추정 {pilot.hover:.0f})" if pilot.hover else ""),
                f"기울기   {'·'.join(dirs) if dirs else '수평'}  (roll {roll}, pitch {pitch})",
                "",
                f"> {pilot.msg}",
                "",
                "T 이륙/코스 시작   L 착륙   스페이스 즉시 정지   ↑/↓ 목표 높이 ±10   Esc 끝내기",
                f"코스: " + " → ".join(f"({x:.0f},{y:.0f})" for x, y, _ in pilot.course) + " → HOME",
                "화면: 크롬 http://localhost:8000",
            ])
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))
    finally:
        if client is not None and not disconnected.is_set():
            for _ in range(10):
                try:
                    await client.write_gatt_char(CHAR_UUID, raw_rc(1500, 1500, 1500, 0), response=False)
                except Exception:  # noqa: BLE001
                    break
                await asyncio.sleep(period)
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001
                pass
        log.close()


def parse_course(s):
    pts = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        v = [float(t) for t in part.split(",")]
        pts.append((v[0], v[1], v[2] if len(v) > 2 else 3.0))
    return pts


def main():
    ap = argparse.ArgumentParser(description="핑키 드론 자율 비행")
    ap.add_argument("--dry", action="store_true", help="BLE를 보내지 않는 시험 모드 (드론을 손으로 들고 확인)")
    ap.add_argument("--goto", nargs=2, type=float, metavar=("X", "Y"),
                    help="이 지점으로 출동 → --hold초 대기 → 복귀 → 착륙")
    ap.add_argument("--hold", type=float, default=5.0, help="--goto 지점에서 머무는 시간(초)")
    ap.add_argument("--course", help='여러 지점: "x,y,초;x,y,초"  (기본: 경기장 가운데 3초)')
    ap.add_argument("--height", type=float, default=H_TARGET, help="비행 높이 cm (기본 50)")
    ap.add_argument("--max-thr", dest="max_thr", type=int, default=THR_MAX, help="최대 스로틀 (기본 205)")
    ap.add_argument("--start-thr", dest="start_thr", type=int, default=THR_START,
                    help="이륙 램프 시작 스로틀 (기본 140, 아직 안 뜨는 값)")
    ap.add_argument("--front", choices=list(FRONTS), default="far",
                    help="이륙 전 드론 앞이 향한 방향: far(먼 벽) near(카메라) left right (화면 기준)")
    ap.add_argument("--name", default="HMSoft", help="드론 BLE 이름 앞부분")
    args = ap.parse_args()
    args.max_thr = int(clamp(args.max_thr, 0, 250))
    args.height = clamp(args.height, 30, H_SOFT_MAX - 20)
    if args.goto:
        args.course_pts = [(args.goto[0], args.goto[1], args.hold)]
    elif args.course:
        args.course_pts = parse_course(args.course)
    else:
        args.course_pts = [(C.ARENA_W / 2, C.ARENA_H / 2, 3.0)]
    for x, y, _ in args.course_pts:
        if not (GEOFENCE + 5 <= x <= C.ARENA_W - GEOFENCE - 5 and GEOFENCE + 5 <= y <= C.ARENA_H - GEOFENCE - 5):
            raise SystemExit(f"지점 ({x:.0f},{y:.0f})가 벽에 너무 가까워요. "
                             f"x {GEOFENCE + 5:.0f}~{C.ARENA_W - GEOFENCE - 5:.0f}, "
                             f"y {GEOFENCE + 5:.0f}~{C.ARENA_H - GEOFENCE - 5:.0f} 안으로 정하세요.")
    try:
        curses.wrapper(lambda scr: asyncio.run(run(scr, args)))
    except KeyboardInterrupt:
        pass
    print("끝. 비행 기록은 flight_*.csv 에 저장됐어요.")


if __name__ == "__main__":
    main()
