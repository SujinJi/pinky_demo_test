#!/usr/bin/env python3
"""
핑키 드론 구조 임무 (관제 프로그램)

  ① 카메라로 경기장 안의 쓰러진 사람(사진)을 찾음
  ② 관제 화면에 "쓰러진 사람 발견! (x, y) — Y: 드론 출동" 표시
  ③ Y를 누르면 드론 자동 출동 → 사람 위에서 5초 머무름 → 이륙한 자리로 복귀 → 착륙

실행 (노트북, ~/pinky_demo_test 폴더, autopilot.py와 같은 폴더):
    source ~/venv_demo/bin/activate
    python mission.py --dry          # 드론 없이 시험 (BLE 안 보냄, 드론은 손으로 들고)
    python mission.py                # 실제 임무
    python mission.py --auto         # 발견하면 3초 뒤 자동 출동 (Y 안 눌러도 됨)

    화면: 크롬 http://localhost:8000
    키:  Y 출동   N 무시   R 다시 찾기   L 착륙   스페이스 즉시 정지   Esc 끝내기

드론 놓는 법: 이륙 자리(HOME)에 드론을 놓고, 드론의 "앞"이 --front 방향(기본: 먼 벽)을 보게 하세요.
"""
import argparse
import asyncio
import curses
import json
import math
import threading
import time

import cv2
import numpy as np

import autopilot as AP
import common as C

# ---------------- 탐지 설정 ----------------
IMGSZ = 1280          # 사진 속 사람이 작아서 크게 봄 (느리면 960)
POSE_CONF = 0.30
ROTATE_CHECK = True   # 화면을 90° 돌려서 한 번 더 (누운 사람에 강함)
ROT_UPRIGHT = 25
ROT_CONF = 0.45
CONFIRM = 3           # 연속으로 이만큼 찾으면 '발견' 확정
SAME_R = 25.0         # 연속 탐지가 이 거리(cm) 안이면 같은 사람
ARRIVE_HOLD = 5.0     # 사람 위에서 머무는 시간(초)


def kp_ok(k, i):
    return k[i][2] > 0.3


def torso_angle(k):
    if not all(kp_ok(k, i) for i in (5, 6, 11, 12)):
        return None, None
    sh = (k[5][:2] + k[6][:2]) / 2
    hp = (k[11][:2] + k[12][:2]) / 2
    v = sh - hp
    a = abs(math.degrees(math.atan2(v[0], -v[1])))
    return (180 - a if a > 90 else a), hp


def unrotate(pts, mode, W, H):
    out = []
    for xr, yr in pts:
        if mode == cv2.ROTATE_90_COUNTERCLOCKWISE:
            out.append((W - 1 - yr, xr))
        else:
            out.append((yr, H - 1 - xr))
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class Detector:
    """별도 스레드: 최신 영상에서 경기장 안의 사람(쓰러진 사람)을 찾음."""

    def __init__(self, trk, calib, strict):
        from ultralytics import YOLO
        self.trk, self.calib, self.strict = trk, calib, strict
        self.pose = YOLO("yolov8n-pose.pt")
        self.enabled = True
        self.streak = 0
        self.last = None            # 마지막으로 찾은 (x, y)
        self.event = None           # 확정된 발견 {"x","y","conf","why"}
        self.dt = 0.0
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def reset(self):
        with self.lock:
            self.streak, self.last, self.event = 0, None, None
        self.trk.boxes = []
        self.enabled = True

    def _people(self, frame):
        H, W = frame.shape[:2]
        people = []
        r = self.pose.predict(frame, imgsz=IMGSZ, conf=POSE_CONF, verbose=False)[0]
        if r.keypoints is not None and len(r.boxes):
            for box, k, cf in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy(),
                                  r.boxes.conf.cpu().numpy()):
                ang, hp = torso_angle(k)
                fallen = ang is not None and ang > 55
                ground = hp if hp is not None else np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                people.append({"box": list(box), "fallen": fallen, "conf": float(cf), "ground": ground,
                               "why": f"ang={ang:.0f}" if ang is not None else "box"})
        if ROTATE_CHECK:
            for mode in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
                fr = cv2.rotate(frame, mode)
                RH, RW = fr.shape[:2]
                rr = self.pose.predict(fr, imgsz=IMGSZ, conf=POSE_CONF, verbose=False)[0]
                if rr.keypoints is None or not len(rr.boxes):
                    continue
                for box, k, cf in zip(rr.boxes.xyxy.cpu().numpy(), rr.keypoints.data.cpu().numpy(),
                                      rr.boxes.conf.cpu().numpy()):
                    ang, _ = torso_angle(k)
                    if ang is None or ang > ROT_UPRIGHT or cf < ROT_CONF:
                        continue
                    if box[0] < 0.02 * RW or box[1] < 0.02 * RH or box[2] > 0.98 * RW or box[3] > 0.98 * RH:
                        continue
                    c = unrotate([(box[0], box[1]), (box[2], box[3])], mode, W, H)
                    ob = [min(c[0][0], c[1][0]), min(c[0][1], c[1][1]),
                          max(c[0][0], c[1][0]), max(c[0][1], c[1][1])]
                    same = [p for p in people if iou(p["box"], ob) > 0.3]
                    if same:
                        for p in same:
                            p["fallen"], p["why"] = True, "rot"
                    else:
                        people.append({"box": ob, "fallen": True, "conf": float(cf), "why": "rot",
                                       "ground": np.array([(ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2])})
        return people

    def _run(self):
        seq = -1
        while True:
            if not self.enabled or self.trk.last_frame is None or self.trk.frame_seq == seq:
                time.sleep(0.05)
                continue
            seq = self.trk.frame_seq
            frame = self.trk.last_frame
            t0 = time.time()
            people = self._people(frame)
            self.dt = time.time() - t0
            best, boxes = None, []
            for p in people:
                fx, fy = C.img_to_floor(self.calib, *p["ground"])
                inside = C.inside_arena(fx, fy, margin=-5)
                victim = inside and (p["fallen"] or not self.strict)
                col = (0, 0, 255) if victim else (0, 200, 0)
                x1, y1, x2, y2 = p["box"]
                boxes.append((x1, y1, x2, y2,
                              f"{'FALLEN' if victim else 'person'} ({fx:.0f},{fy:.0f}) {p['why']}", col))
                if victim and (best is None or p["conf"] > best[2]):
                    best = (fx, fy, p["conf"], p["why"])
            if not self.enabled:
                continue
            self.trk.boxes = boxes
            with self.lock:
                if best is None:
                    self.streak = 0
                    continue
                if self.last is not None and math.hypot(best[0] - self.last[0], best[1] - self.last[1]) > SAME_R:
                    self.streak = 0
                self.streak += 1
                self.last = best[:2]
                if self.streak >= CONFIRM and self.event is None:
                    self.event = {"type": "fallen", "x_cm": round(best[0], 1), "y_cm": round(best[1], 1),
                                  "conf": round(best[2], 2), "why": best[3], "t": time.time()}
                    with open("latest_event.json", "w") as f:
                        json.dump(self.event, f, ensure_ascii=False)
                    print("[ALERT]", json.dumps(self.event, ensure_ascii=False), flush=True)


def clamp_target(x, y):
    m = AP.GEOFENCE + 8
    return AP.clamp(x, m, C.ARENA_W - m), AP.clamp(y, m, C.ARENA_H - m)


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
    trk = AP.Tracker(calib)
    show(["사람 찾는 모델 준비 중... (처음에는 내려받느라 조금 걸려요)"])
    det = Detector(trk, calib, args.strict)
    args.course_pts = []
    pilot = AP.Pilot(args, trk)
    pilot.msg = "쓰러진 사람을 찾는 중..."

    client = None
    disconnected = asyncio.Event()
    if not args.dry:
        from bleak import BleakClient, BleakScanner
        show([f"드론 찾는 중... ('{args.name}'로 시작하는 BLE 기기)", "드론 배터리를 연결해 두세요."])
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

    phase = "SEARCH"          # SEARCH → ALERT → MISSION → COMPLETE
    alert_t = None
    target = None
    period = 1.0 / AP.SEND_HZ
    t_prev = time.monotonic()
    quit_req = False
    sent = 0
    log = []

    def launch():
        nonlocal phase
        pilot.course = [(target[0], target[1], args.hold)]
        pilot.state = "WAIT"
        pilot.key(ord("t"))
        if pilot.state == "TAKEOFF":
            phase = "MISSION"
            det.enabled = False                       # 비행 중에는 드론 추적에 집중
            log.append(time.strftime("%H:%M:%S") + f" 드론 출동 → ({target[0]:.0f}, {target[1]:.0f})")

    try:
        while True:
            t0 = time.monotonic()
            dt = t0 - t_prev
            t_prev = t0

            # ---- 키 ----
            while True:
                k = stdscr.getch()
                if k == -1:
                    break
                if k == 27:
                    quit_req = True
                    if pilot.state in ("TAKEOFF", "FLY"):
                        pilot.start_land("Esc")
                elif k in (ord("y"), ord("Y")) and phase == "ALERT":
                    launch()
                elif k in (ord("n"), ord("N")) and phase == "ALERT":
                    log.append(time.strftime("%H:%M:%S") + " 발견 무시")
                    phase, target = "SEARCH", None
                    det.reset()
                elif k in (ord("r"), ord("R")) and phase in ("COMPLETE", "SEARCH") \
                        and pilot.state in ("WAIT", "DONE", "KILL"):
                    phase, target = "SEARCH", None
                    det.reset()
                    pilot.course, pilot.home = [], None
                    pilot.msg = "쓰러진 사람을 찾는 중..."
                else:
                    pilot.key(k) if k not in (ord("t"), ord("T")) else None
            if quit_req and pilot.state in ("WAIT", "DONE", "KILL"):
                break

            # ---- 임무 단계 ----
            if phase == "SEARCH" and det.event is not None:
                target = clamp_target(det.event["x_cm"], det.event["y_cm"])
                phase, alert_t = "ALERT", t0
                log.append(time.strftime("%H:%M:%S") +
                           f" 쓰러진 사람 발견 ({det.event['x_cm']:.0f}, {det.event['y_cm']:.0f})")
                det.enabled = False
            if phase == "ALERT" and args.auto and t0 - alert_t > 3.0:
                launch()
            if phase == "MISSION" and pilot.state == "DONE":
                phase = "COMPLETE"
                log.append(time.strftime("%H:%M:%S") + " 임무 완료 (복귀·착륙)")
                with open("mission_done.json", "w") as f:
                    json.dump({"status": "done", "target": target, "t": time.time()}, f)
                print("[DONE]", json.dumps({"target": target}), flush=True)
            if phase == "MISSION" and pilot.state == "KILL":
                phase = "COMPLETE"
                log.append(time.strftime("%H:%M:%S") + " 임무 중단 (즉시 정지)")

            roll, pitch, yaw, thr = pilot.step(dt)
            alert_txt = {
                "ALERT": f"FALLEN PERSON at ({target[0]:.0f},{target[1]:.0f})  -  press Y" if target else None,
                "MISSION": f"DRONE DISPATCHED -> ({target[0]:.0f},{target[1]:.0f})" if target else None,
                "COMPLETE": "MISSION COMPLETE",
            }.get(phase)
            trk.overlay["alert"] = alert_txt

            if client is not None:
                if disconnected.is_set():
                    pilot.thr, pilot.state = 0.0, "KILL"
                    pilot.msg = "!! BLE 연결 끊김 → 드론이 스스로 모터를 꺼요. Esc로 끝내고 다시 실행"
                else:
                    try:
                        await client.write_gatt_char(AP.CHAR_UUID, AP.raw_rc(roll, pitch, yaw, thr),
                                                     response=False)
                        sent += 1
                    except Exception as e:  # noqa: BLE001
                        pilot.msg = f"!! 보내기 실패: {e}"

            # ---- 관제 화면 ----
            pose, vel, age = trk.get()
            seen = pose is not None and age < AP.LOST_S
            big = {
                "SEARCH": f"탐색 중...  (사람 찾기 {det.dt:.1f}초/회, 연속 {det.streak}/{CONFIRM})",
                "ALERT": (f"쓰러진 사람 발견!  위치 ({target[0]:.0f}, {target[1]:.0f}) cm   "
                          + ("→ 3초 뒤 자동 출동" if args.auto else "→ Y: 드론 출동   N: 무시")) if target else "",
                "MISSION": f"드론 출동 중 → ({target[0]:.0f}, {target[1]:.0f})  사람 위에서 {args.hold:.0f}초 대기 후 복귀"
                if target else "",
                "COMPLETE": "임무 완료 (복귀·착륙).  R: 다시 탐색   Esc: 끝내기",
            }[phase]
            show([
                f"===== 핑키 드론 관제 =====   [{'시험 모드: BLE 안 보냄' if args.dry else '실제 비행'}]"
                f"   카메라 {trk.fps:.0f}fps   보낸 신호 {sent}",
                "",
                big,
                "",
                f"드론 상태  {pilot.state:8s}  " + (f"x {pose[0]:5.0f}  y {pose[1]:5.0f}  h {pose[2]:4.0f} cm"
                                                   if seen else "드론 마커 안 보임"),
                f"스로틀     {thr:5.1f} / {args.max_thr}" + (f"  (호버 {pilot.hover:.0f})" if pilot.hover else "")
                + f"   목표 높이 {pilot.h_target:.0f}cm",
                f"> {pilot.msg}",
                "",
                "기록:",
                *["  " + s for s in log[-6:]],
                "",
                "Y 출동  N 무시  R 다시 탐색  L 착륙  스페이스 즉시 정지  ↑/↓ 높이  Esc 끝내기",
                "화면: 크롬 http://localhost:8000",
            ])
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))
    finally:
        if client is not None and not disconnected.is_set():
            for _ in range(10):
                try:
                    await client.write_gatt_char(AP.CHAR_UUID, AP.raw_rc(1500, 1500, 1500, 0), response=False)
                except Exception:  # noqa: BLE001
                    break
                await asyncio.sleep(period)
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001
                pass


def main():
    ap = argparse.ArgumentParser(description="핑키 드론 구조 임무 (관제)")
    ap.add_argument("--dry", action="store_true", help="BLE를 보내지 않는 시험 모드")
    ap.add_argument("--auto", action="store_true", help="발견하면 3초 뒤 자동 출동")
    ap.add_argument("--strict", action="store_true",
                    help="누운 자세로 판단된 사람만 (기본: 경기장 안의 사람은 모두 쓰러진 사람으로 봄)")
    ap.add_argument("--hold", type=float, default=ARRIVE_HOLD, help="사람 위에서 머무는 시간(초)")
    ap.add_argument("--height", type=float, default=AP.H_TARGET, help="비행 높이 cm (기본 50)")
    ap.add_argument("--max-thr", dest="max_thr", type=int, default=AP.THR_MAX)
    ap.add_argument("--start-thr", dest="start_thr", type=int, default=AP.THR_START)
    ap.add_argument("--front", choices=list(AP.FRONTS), default="far")
    ap.add_argument("--name", default="HMSoft")
    args = ap.parse_args()
    args.max_thr = int(AP.clamp(args.max_thr, 0, 250))
    args.height = AP.clamp(args.height, 30, AP.H_SOFT_MAX - 20)
    try:
        curses.wrapper(lambda scr: asyncio.run(run(scr, args)))
    except KeyboardInterrupt:
        pass
    print("끝.")


if __name__ == "__main__":
    main()
