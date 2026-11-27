"""
STEP 2 - 바닥 좌표 맞추기 (카메라를 옮길 때마다 다시 실행)
바닥 마커 ID 10~13을 README 그림대로 놓고 실행하세요.
- 화면 → 바닥(cm) 변환(H)과 카메라 위치(높이 포함)를 calib.json에 저장
실행: python step2_calib.py
"""
import cv2
import numpy as np
import common as C

cap = C.open_camera()
print("바닥 마커 4개를 찾는 중... (10초)")
best = None
for _ in range(60):                     # several frames, keep one with all 4 markers
    ok, frame = cap.read()
    if not ok:
        continue
    found = C.detect_markers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if all(m in found for m in C.FLOOR_MARKERS):
        best = (frame, found)
        break
cap.release()
if best is None:
    raise SystemExit("바닥 마커 10~13을 모두 찾지 못했어요. step1_camera.py로 화면을 확인하세요.")

frame, found = best
h, w = frame.shape[:2]
K = C.approx_camera_matrix(w, h)
dist = np.zeros(5)

# 4 point correspondences: the CENTRE of each floor marker (works whichever way a marker is turned)
obj, img = [], []
for mid, (cx, cy) in C.FLOOR_MARKERS.items():
    obj.append([cx, cy, 0.0])
    img.append(found[mid].mean(axis=0))
obj = np.array(obj, np.float64)
img = np.array(img, np.float64)

# floor homography (exact for points on the floor)
H, _ = cv2.findHomography(img, obj[:, :2])

# camera pose (for the drone marker height later)
ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
R, _ = cv2.Rodrigues(rvec)                 # floor -> camera
R_c2f = R.T
t_c2f = (-R.T @ tvec).flatten()            # camera position in floor frame
proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))

C.save_calib({
    "image_size": [w, h],
    "K": K.tolist(),
    "H_img2floor": H.tolist(),
    "R_cam2floor": R_c2f.tolist(),
    "t_cam2floor": t_c2f.tolist(),
    "reproj_err_px": err,
})
print(f"저장 완료: calib.json")
print(f"카메라 위치 (cm): x={t_c2f[0]:.0f}, y={t_c2f[1]:.0f}, 높이={t_c2f[2]:.0f}")
print(f"재투영 오차: {err:.1f} px  (10 px 이하면 좋아요. 크면 CAM_HFOV_DEG 값을 바꿔 보세요)")
if t_c2f[2] < 0:
    print("⚠️ 높이가 음수예요. 마커 방향이 README와 다르게 놓였을 수 있어요.")

vis = frame.copy()
calib = C.load_calib()
C.draw_arena(vis, calib)
cv2.imwrite("calib_check.jpg", vis)
print("calib_check.jpg: 노란 사각형이 공간 바닥 테두리와 맞으면 성공")
