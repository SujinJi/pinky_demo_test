"""
STEP 3 - 쓰러진 사람 / 불 / 연기 감지 테스트 (파이 CPU)
실행: python step3_detect.py            → 브라우저 http://<파이>.local:8000
     python step3_detect.py --no-fire  (사람만)
     python step3_detect.py --src test_images   (웹캠 없이: 폴더 안 사진을 2초씩 돌려 가며 시험)
     python step3_detect.py --src 영상.mp4        (영상 파일로 시험)
- 처음 실행할 때 모델 파일을 인터넷에서 받아요 (pose 약 7MB, 불·연기 약 6MB)
- 같은 상태가 3번 연속 보이면 [ALERT]를 출력하고 latest_event.json에 저장해요
"""
import argparse
import json
import math
import time

import cv2
import numpy as np
from ultralytics import YOLO

import common as C

# ---------------- settings you may edit ----------------
IMGSZ = 416               # smaller = faster, larger = finds smaller things
POSE_CONF = 0.35
FIRE_CONF = 0.50
FALLEN_ANGLE = 55         # torso angle from image vertical (deg) above which = lying
FALLEN_ASPECT = 1.2       # or bbox width/height above this = lying
CONFIRM_FRAMES = 3
ROTATE_CHECK = True       # 화면을 90° 돌려 한 번 더 찾기 (누운 사람에 강함, 대신 약 3배 느림)
ROT_UPRIGHT = 25          # 돌린 화면에서 몸통 각도가 이보다 작아야 '누운 사람'으로 인정
ROT_CONF = 0.5
FIRE_EVERY = 2            # run the fire/smoke model every N frames
# --------------------------------------------------------

ap = argparse.ArgumentParser()
ap.add_argument("--no-fire", action="store_true")
ap.add_argument("--src", help="웹캠 대신 사진 폴더 / 사진 파일 / 영상 파일")
args = ap.parse_args()

import os
calib = C.load_calib() if os.path.exists(C.CALIB_FILE) else None
if calib is None:
    print("calib.json 없음 → 세트장 없이 시험 모드 (좌표는 화면 픽셀, 위치 제한 없음)")
pose = YOLO("yolov8n-pose.pt")
fire = None
if not args.no_fire:
    from huggingface_hub import hf_hub_download
    fire = YOLO(hf_hub_download(repo_id="rabahdev/fire-smoke-yolov8n", filename="best.pt"))
    print("[fire] classes:", fire.names)

class FileSource:
    """사진 폴더·사진·영상을 웹캠처럼 읽기 (사진은 한 장을 SHOW_FRAMES번 반복)"""
    SHOW_FRAMES = 12

    def __init__(self, src):
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        self.video = None
        if os.path.isdir(src):
            self.files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(exts))
        elif src.lower().endswith(exts):
            self.files = [src]
        else:
            self.files = []
            self.video = cv2.VideoCapture(src)
            if not self.video.isOpened():
                raise SystemExit(f"열 수 없어요: {src}")
        if self.video is None and not self.files:
            raise SystemExit(f"사진이 없어요: {src}  (jpg/png를 넣어 주세요)")
        self.i, self.k, self.img = -1, 0, None
        print(f"[src] {src}  ({len(self.files)}장)" if self.files else f"[src] 영상 {src}")

    def read(self):
        if self.video is not None:
            ok, f = self.video.read()
            if not ok:                                   # 끝나면 처음부터
                self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, f = self.video.read()
            return ok, f
        if self.img is None or self.k >= self.SHOW_FRAMES:
            self.i = (self.i + 1) % len(self.files)
            self.img = cv2.imread(self.files[self.i])
            self.k = 0
            if self.img is None:
                return False, None
            h, w = self.img.shape[:2]
            if w > 1280:
                self.img = cv2.resize(self.img, (1280, int(h * 1280 / w)))
            print(f"--- 사진 {self.i + 1}/{len(self.files)}: {os.path.basename(self.files[self.i])}")
        self.k += 1
        time.sleep(0.05)
        return True, self.img.copy()


cap = FileSource(args.src) if args.src else C.open_camera()
st = C.Streamer()
streak = {"fallen": 0, "fire": 0, "smoke": 0}
last_fire = []
t0, n = time.time(), 0


def kp_ok(k, i):
    return k[i][2] > 0.3


def torso_angle(k):
    """어깨 중심 - 엉덩이 중심 선이 화면 세로와 이루는 각도 (0 = 서 있음, 90 = 누움). 관절이 안 보이면 None"""
    if not all(kp_ok(k, i) for i in (5, 6, 11, 12)):
        return None, None
    sh = (k[5][:2] + k[6][:2]) / 2
    hp = (k[11][:2] + k[12][:2]) / 2
    v = sh - hp
    a = abs(math.degrees(math.atan2(v[0], -v[1])))
    return (180 - a if a > 90 else a), hp


def _unrotate(pts, mode, W, H):
    """돌린 화면의 좌표 → 원래 화면 좌표"""
    out = []
    for xr, yr in pts:
        if mode == cv2.ROTATE_90_COUNTERCLOCKWISE:
            out.append((W - 1 - yr, xr))
        else:                                            # ROTATE_90_CLOCKWISE
            out.append((yr, H - 1 - xr))
    return out


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def find_people(frame):
    """사람 찾기 + 쓰러짐 판단.
    1) 원래 화면: 몸통 각도 > FALLEN_ANGLE 이면 쓰러짐 (관절이 안 보이면, 화면 가장자리에 잘리지 않은 넓은 상자만 쓰러짐)
    2) 화면을 90° 양쪽으로 돌려서 한 번 더: 돌린 화면에서 '서 있는' 사람 = 원래는 누운 사람
       (이 모델은 서 있는 사람을 훨씬 잘 찾기 때문)"""
    H, W = frame.shape[:2]
    people = []
    r = pose.predict(frame, imgsz=IMGSZ, conf=POSE_CONF, verbose=False)[0]
    if r.keypoints is not None and len(r.boxes):
        for box, k, cf in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = box
            aspect = (x2 - x1) / max(1.0, (y2 - y1))
            ang, hp = torso_angle(k)
            mx, my = 0.02 * W, 0.02 * H
            edge = x1 < mx or y1 < my or x2 > W - mx or y2 > H - my       # 화면 밖으로 잘린 사람
            if ang is not None:
                fallen, why = ang > FALLEN_ANGLE, f"ang={ang:.0f}"
            else:
                fallen, why = (aspect > FALLEN_ASPECT and not edge), f"asp={aspect:.2f}"
            ground = hp if hp is not None else np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            people.append({"box": [x1, y1, x2, y2], "fallen": fallen, "why": why, "conf": float(cf),
                           "ground": ground, "kps": [(p[0], p[1]) for p in k if p[2] > 0.3]})
    if ROTATE_CHECK:
        for mode in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
            fr = cv2.rotate(frame, mode)
            RH, RW = fr.shape[:2]
            rr = pose.predict(fr, imgsz=IMGSZ, conf=POSE_CONF, verbose=False)[0]
            if rr.keypoints is None or not len(rr.boxes):
                continue
            for box, k, cf in zip(rr.boxes.xyxy.cpu().numpy(), rr.keypoints.data.cpu().numpy(), rr.boxes.conf.cpu().numpy()):
                ang, _ = torso_angle(k)
                if ang is None or ang > ROT_UPRIGHT or cf < ROT_CONF:   # 돌린 화면에서 확실히 서 있어야 함
                    continue
                if box[0] < 0.02 * RW or box[1] < 0.02 * RH or box[2] > 0.98 * RW or box[3] > 0.98 * RH:   # 잘린 사람 제외
                    continue
                c = _unrotate([(box[0], box[1]), (box[2], box[3])], mode, W, H)
                ob = [min(c[0][0], c[1][0]), min(c[0][1], c[1][1]), max(c[0][0], c[1][0]), max(c[0][1], c[1][1])]
                same = [p for p in people if _iou(p["box"], ob) > 0.3]
                if same:
                    for p in same:
                        if p["why"].startswith("ang=") and not p["fallen"] and float(p["why"][4:]) < 30:
                            continue                           # 원래 화면에서 확실히 서 있으면 그대로 둠
                        p["fallen"], p["why"] = True, "rot"
                else:
                    kp = _unrotate([(p[0], p[1]) for p in k if p[2] > 0.3], mode, W, H)
                    people.append({"box": ob, "fallen": True, "why": "rot", "conf": float(cf),
                                   "ground": np.array([(ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2]), "kps": kp})
    return people


def emit(kind, x, y, conf):
    ev = {"type": kind, "x_cm": round(x, 1), "y_cm": round(y, 1), "conf": round(conf, 2), "t": time.time()}
    print("[ALERT]", json.dumps(ev, ensure_ascii=False))
    with open("latest_event.json", "w") as f:
        json.dump(ev, f)


while True:
    ok, frame = cap.read()
    if not ok:
        continue
    n += 1
    seen = {"fallen": None, "fire": None, "smoke": None}

    # ---- people ----
    for p in find_people(frame):
        x1, y1, x2, y2 = p["box"]
        fallen = p["fallen"]
        fx, fy = C.img_to_floor(calib, *p["ground"])
        col = (0, 0, 255) if fallen else (0, 200, 0)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        for (kx, ky) in p["kps"]:
            cv2.circle(frame, (int(kx), int(ky)), 3, (255, 255, 0), -1)
        C.put(frame, f"{'FALLEN' if fallen else 'person'} {p['why']}", (int(x1), max(15, int(y1) - 8)), col, 0.6)
        C.put(frame, f"({fx:.0f},{fy:.0f})", (int(x1), int(y2) + 22), col, 0.6)
        if fallen and (calib is None or C.inside_arena(fx, fy)):
            if seen["fallen"] is None or p["conf"] > seen["fallen"][2]:
                seen["fallen"] = (fx, fy, p["conf"])

    # ---- fire / smoke ----
    if fire is not None:
        if n % FIRE_EVERY == 0:
            rf = fire.predict(frame, imgsz=IMGSZ, conf=FIRE_CONF, verbose=False)[0]
            last_fire = [(b, fire.names[int(c)].lower(), float(s)) for b, c, s in
                         zip(rf.boxes.xyxy.cpu().numpy(), rf.boxes.cls.cpu().numpy(), rf.boxes.conf.cpu().numpy())]
        for (x1, y1, x2, y2), name, s in last_fire:
            fx, fy = C.img_to_floor(calib, (x1 + x2) / 2, (y1 + y2) / 2)
            col = (0, 140, 255) if name == "fire" else (200, 200, 200)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            C.put(frame, f"{name} {s:.2f} ({fx:.0f},{fy:.0f})cm", (int(x1), int(y1) - 8), col, 0.6)
            if name in seen and (calib is None or C.inside_arena(fx, fy)) and (seen[name] is None or s > seen[name][2]):
                seen[name] = (fx, fy, s)

    # ---- confirm over several frames ----
    for kind in streak:
        if seen[kind]:
            streak[kind] += 1
            if streak[kind] == CONFIRM_FRAMES:
                emit(kind, *seen[kind])
        else:
            streak[kind] = 0

    C.draw_arena(frame, calib)
    # ---- 마커 표시: 바닥 마커(10~13)는 노란색, 드론 마커는 자홍색, 그 밖의 마커는 회색 ----
    markers = C.detect_markers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    for mid, c in markers.items():
        if mid in C.FLOOR_MARKERS:
            col = (0, 255, 255)
        elif mid == C.DRONE_MARKER_ID:
            col = (255, 0, 255)
        else:
            col = (200, 200, 200)
        cv2.polylines(frame, [c.astype(int)], True, col, 2)
        C.put(frame, f"ID {mid}", (int(c[0][0]), int(c[0][1]) - 8), col, 0.6)
    floor_ok = sorted(m for m in markers if m in C.FLOOR_MARKERS)
    C.put(frame, f"floor markers: {floor_ok}", (20, 75),
          (0, 255, 0) if len(floor_ok) == len(C.FLOOR_MARKERS) else (0, 0, 255), 0.6)
    C.put(frame, f"{n / (time.time() - t0):.1f} fps", (20, 40))
    st.update(frame)
