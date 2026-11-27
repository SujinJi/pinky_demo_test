"""
Shared helpers for the Pinky drone demo tests.
- open_camera(): phone IP Webcam (URL) or USB webcam (index)
- Streamer: shows the processed video in your laptop browser (http://<pi>.local:8000)
- ArUco detection, approximate camera matrix, floor calibration load/save
Units: cm. Floor frame: origin = marker ID 10 corner side (see README), x along the 150 cm side,
y along the 90 cm side, z up.
"""
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_FILE = os.path.join(HERE, "calib.json")

# ---------------- settings you may edit ----------------
CAM_INDEX = "http://192.168.204.22:8080/video"
CAM_W, CAM_H = 1280, 720
CAM_HFOV_DEG = 74.0
ARENA_W, ARENA_H = 183.0, 180.0 # cm
MARKER_INSET = 10.0            # floor marker centre: this many cm from both walls
FLOOR_MARKER_SIZE = 10.0       # cm (black square, only the centre is used)
DRONE_MARKER_SIZE = 5.0
DRONE_MARKER_ID = 1
STREAM_PORT = 8000
# floor marker centres (cm): 10 = origin corner, 11 = along x, 12 = far corner, 13 = along y
FLOOR_MARKERS = {
    10: (MARKER_INSET, MARKER_INSET),
    11: (ARENA_W - MARKER_INSET, MARKER_INSET),
    12: (ARENA_W - MARKER_INSET, ARENA_H - MARKER_INSET),
    13: (MARKER_INSET, ARENA_H - MARKER_INSET),
}
# --------------------------------------------------------

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_params = cv2.aruco.DetectorParameters()
_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
ARUCO = cv2.aruco.ArucoDetector(ARUCO_DICT, _params)


def open_camera():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit("웹캠을 열 수 없어요. USB 연결과 `ls /dev/video*`를 확인하세요.")
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("웹캠에서 영상을 읽지 못했어요.")
    print(f"[camera] {frame.shape[1]}x{frame.shape[0]}")
    return cap


def approx_camera_matrix(w, h, hfov_deg=CAM_HFOV_DEG):
    """Pinhole approximation from the horizontal FOV (good enough for this demo)."""
    fx = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[fx, 0, w / 2.0], [0, fx, h / 2.0], [0, 0, 1]], dtype=np.float64)


def detect_markers(gray):
    corners, ids, _ = ARUCO.detectMarkers(gray)
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.flatten()):
            out[int(i)] = c.reshape(4, 2)
    return out


def marker_object_points(size):
    """3D corners of a marker in its own frame (TL, TR, BR, BL), z = 0."""
    s = size / 2.0
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)


# ---------------- calibration file ----------------
def save_calib(d):
    with open(CALIB_FILE, "w") as f:
        json.dump(d, f, indent=2)


def load_calib():
    if not os.path.exists(CALIB_FILE):
        raise SystemExit("calib.json이 없어요. 먼저 `python step2_calib.py`를 실행하세요.")
    with open(CALIB_FILE) as f:
        d = json.load(f)
    d["K"] = np.array(d["K"])
    d["H_img2floor"] = np.array(d["H_img2floor"])
    d["R_cam2floor"] = np.array(d["R_cam2floor"])
    d["t_cam2floor"] = np.array(d["t_cam2floor"])
    return d


def img_to_floor(calib, u, v):
    """Pixel -> floor (cm) for points that lie ON the floor (z = 0)."""
    if calib is None:                       # 캘 없이 시험: 화면 픽셀 좌표 그대로
        return float(u), float(v)
    p = calib["H_img2floor"] @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def inside_arena(x, y, margin=5.0):
    return -margin <= x <= ARENA_W + margin and -margin <= y <= ARENA_H + margin


# ---------------- browser video stream ----------------
class Streamer:
    """MJPEG stream: open http://<pi-hostname>.local:8000 on your laptop."""

    def __init__(self, port=STREAM_PORT):
        self._jpg = None
        self._lock = threading.Lock()
        streamer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path != "/":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with streamer._lock:
                            jpg = streamer._jpg
                        if jpg is not None:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self._srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        print(f"[stream] 노트북 브라우저에서 http://<파이 호스트이름>.local:{port} 를 여세요")

    def update(self, frame, scale=0.6):
        small = cv2.resize(frame, None, fx=scale, fy=scale)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self._lock:
                self._jpg = buf.tobytes()


def put(img, text, org, color=(255, 255, 255), scale=0.7):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_arena(img, calib):
    """Draw the arena outline (floor) projected into the image."""
    if calib is None:
        put(img, "NO CALIB - pixel coords", (20, 110), (0, 200, 255), 0.6)
        return
    Hinv = np.linalg.inv(calib["H_img2floor"])
    pts = []
    for x, y in ((0, 0), (ARENA_W, 0), (ARENA_W, ARENA_H), (0, ARENA_H)):
        p = Hinv @ np.array([x, y, 1.0])
        pts.append((int(p[0] / p[2]), int(p[1] / p[2])))
    cv2.polylines(img, [np.array(pts, np.int32)], True, (0, 255, 255), 2)
    put(img, "(0,0)", pts[0], (0, 255, 255), 0.6)


# ---- phone camera (IP Webcam): always keep only the newest frame ----
class _PhoneCam:
    def __init__(self, url):
        self.url, self.frame, self.lock = url, None, threading.Lock()
        self.stop = threading.Event()
        self.cap = cv2.VideoCapture(url)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            ok, f = self.cap.read()
            if self.stop.is_set():
                break
            if not ok:
                print("[camera] 휴대폰 영상 끊김, 다시 연결 중...")
                time.sleep(1.0)
                self.cap.release()
                self.cap = cv2.VideoCapture(self.url)
                continue
            with self.lock:
                self.frame = f

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return True, self.frame.copy()

    def isOpened(self):
        return True

    def release(self):
        # stop the reader thread BEFORE releasing, otherwise read() on a released capture segfaults
        self.stop.set()
        self.thread.join(timeout=5.0)
        self.cap.release()


_usb_open_camera = open_camera


def open_camera():
    if not isinstance(CAM_INDEX, str):
        return _usb_open_camera()
    cam = _PhoneCam(CAM_INDEX)
    for _ in range(100):
        ok, f = cam.read()
        if ok:
            print(f"[camera] phone {f.shape[1]}x{f.shape[0]}")
            return cam
        time.sleep(0.1)
    raise SystemExit("휴대폰 카메라에 연결할 수 없어요. IP Webcam의 Start server와 주소(CAM_INDEX)를 확인하세요.")
FLOOR_MARKERS = {10: (10.0, 10.0), 11: (167.0, 16.0), 12: (167.0, 164.0), 13: (16.0, 164.0)}
