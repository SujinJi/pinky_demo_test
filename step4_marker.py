"""
STEP 4 - 드론 마커(ID 0) 위치 추적 테스트 (드론 없이 손으로 들고)
실행: python step4_marker.py   → 브라우저 http://<파이>.local:8000
- 마커 종이를 손바닥에 올리고 공간 위 약 60cm 높이에서 움직여 보세요
- 화면과 터미널에 x, y, 높이(cm)가 나와요. 줄자로 잰 값과 비교해 보세요
"""
import time
import cv2
import numpy as np
import common as C

calib = C.load_calib()
K, dist = calib["K"], np.zeros(5)
R_c2f, t_c2f = calib["R_cam2floor"], calib["t_cam2floor"]
obj = C.marker_object_points(C.DRONE_MARKER_SIZE)

cap = C.open_camera()
st = C.Streamer()
t0, n, last_print = time.time(), 0, 0
target = (C.ARENA_W / 2, C.ARENA_H / 2)        # arena centre, used later as the hover point

while True:
    ok, frame = cap.read()
    if not ok:
        continue
    n += 1
    found = C.detect_markers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    C.draw_arena(frame, calib)
    if C.DRONE_MARKER_ID in found:
        c = found[C.DRONE_MARKER_ID]
        ok, rvec, tvec = cv2.solvePnP(obj, c, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        p = R_c2f @ tvec.flatten() + t_c2f            # marker centre in floor frame (cm)
        x, y, z = p
        ex, ey = target[0] - x, target[1] - y
        cv2.polylines(frame, [c.astype(int)], True, (255, 0, 255), 3)
        u, v = c.mean(axis=0).astype(int)
        C.put(frame, f"drone x={x:.0f} y={y:.0f} h={z:.0f} cm", (u + 15, v), (255, 0, 255))
        C.put(frame, f"to centre: dx={ex:+.0f} dy={ey:+.0f} cm", (u + 15, v + 28), (255, 0, 255), 0.6)
        if time.time() - last_print > 0.5:
            print(f"x={x:6.1f}  y={y:6.1f}  h={z:6.1f} cm   (가운데까지 dx={ex:+.0f}, dy={ey:+.0f})")
            last_print = time.time()
    else:
        C.put(frame, "drone marker (ID 0) not found", (20, 75), (0, 0, 255))
    C.put(frame, f"{n / (time.time() - t0):.1f} fps", (20, 40))
    st.update(frame)
