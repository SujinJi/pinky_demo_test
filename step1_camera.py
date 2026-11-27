"""
STEP 1 - 웹캠이 공간 전체를 보는지 확인
실행: python step1_camera.py   → 노트북 브라우저에서 http://<파이>.local:8000
- 노란 글씨로 보이는 바닥 마커(ID 10~13)가 4개 모두 잡히면 카메라 위치 OK
- 끝내기: Ctrl+C  (현재 화면은 snapshot.jpg로 저장)
"""
import time
import cv2
import common as C

cap = C.open_camera()
st = C.Streamer()
t0, n = time.time(), 0
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = C.detect_markers(gray)
        for mid, c in found.items():
            cv2.polylines(frame, [c.astype(int)], True, (0, 255, 0), 2)
            C.put(frame, f"ID {mid}", tuple(c[0].astype(int)), (0, 255, 255))
        floor_ok = sorted(m for m in found if m in C.FLOOR_MARKERS)
        n += 1
        fps = n / (time.time() - t0)
        C.put(frame, f"floor markers: {floor_ok}  (need [10, 11, 12, 13])", (20, 40),
              (0, 255, 0) if len(floor_ok) == 4 else (0, 0, 255))
        C.put(frame, f"{fps:.1f} fps", (20, 75))
        st.update(frame)
        last = frame
except KeyboardInterrupt:
    cv2.imwrite("snapshot.jpg", last)
    print("snapshot.jpg 저장")
