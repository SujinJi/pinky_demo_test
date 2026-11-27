# 월요일 테스트 가이드: 웹캠 · AI 가속기 · 감지 · 마커 추적

순서대로 하면 돼요. 각 단계의 **"성공 기준"**이 보이면 다음 단계로 넘어가세요.

| 단계 | 파일 | 확인하는 것 |
|---|---|---|
| 0 | (설치) | 파일 복사, 프로그램 설치 |
| A | (AI 가속기) | AI 가속기가 인식되는지 |
| 1 | `step1_camera.py` | 웹캠이 공간 전체와 바닥 마커 4개를 보는지 |
| 2 | `step2_calib.py` | 화면 위치를 바닥 좌표(cm)로 바꾸는 계산 |
| 3 | `step3_detect.py` | 쓰러진 사람 · 불 · 연기 감지와 위치 |
| 4 | `step4_marker.py` | 드론 마커를 손으로 들고 위치(x, y, 높이) 추적 |

화면은 **노트북 브라우저**로 봐요: `http://<파이 호스트이름>.local:8000`
(예: `http://pinkydemo.local:8000`). 끝낼 때는 터미널에서 `Ctrl+C`.

---

## 0. 설치 (오늘 밤에 미리 해도 돼요)

**노트북에서** 폴더를 파이로 복사:
```bash
scp -r pinky_demo_test 사용자이름@pinkydemo.local:~/
```

**파이에서** (SSH 접속 후):
```bash
python3 -m venv --system-site-packages ~/demo      # 처음 한 번만
source ~/demo/bin/activate
pip install ultralytics huggingface_hub bleak
```
- `ultralytics`가 PyTorch까지 설치해서 **10~20분** 걸려요. 오늘 밤에 걸어 두면 좋아요.
- 이후 새 터미널을 열 때마다 `source ~/demo/bin/activate`를 먼저 하세요.

---

## A. AI 가속기 설치 (내일 도착하면)

1. 파이 전원을 끄고 **쿨러 → 연장 헤더(16mm) → 스페이서 → AI 보드** 순서로 조립해요.
   리본 케이블은 파이의 **PCIe 단자**에 끝까지 넣고 걸쇠를 내려요.
2. 파이를 켜고:
   ```bash
   sudo raspi-config        # Advanced Options → PCIe Speed → Gen 3 → 재부팅
   sudo apt install hailo-all
   sudo reboot
   hailortcli fw-control identify
   ```
3. **성공 기준**: `Hailo-8L`(또는 `Hailo-8`)이라는 글자가 나와요.

> 이 테스트 코드는 **파이 CPU로 돌아가서 AI 가속기가 없어도 동작해요.** 가속기는 인식만 확인해 두고,
> 속도가 부족하면 그때 가속기용으로 바꿔요.

---

## 바닥 마커 놓기 (1단계 전에)

`floor_markers_10-13.pdf`를 **100% 실제 크기**로 인쇄해요 (마커 한 변 10cm). 아래쪽 자가 100mm인지 확인하세요.
각 마커의 **가운데**가 그 모서리의 **두 벽에서 각각 10cm** 떨어지게 바닥에 테이프로 붙여요.

```
                 (먼 쪽 긴 벽)
     ID 13 ●───────────────────────● ID 12        y = 90 cm
           │                       │
           │     공간 150 × 90cm    │
           │                       │
     ID 10 ●───────────────────────● ID 11        y = 0
          x = 0                  x = 150
                     📷
          카메라: 이쪽 긴 변 가운데, 벽 밖 약 20cm, 높이 1.5m, 공간 가운데를 향해 아래로
```
- **ID 10**은 카메라 쪽에서 봤을 때 **왼쪽 앞** 모서리예요. 여기가 좌표 (0, 0)이에요.
- 마커가 **어느 방향으로 돌아가 있어도** 괜찮아요. 가운데 위치만 맞으면 돼요.
- 계산이 끝나면 바닥 마커는 치워도 돼요. **카메라를 움직이면 2단계를 다시** 하세요.

---

## 1. 카메라 확인 · `step1_camera.py`

```bash
cd ~/pinky_demo_test && source ~/demo/bin/activate
python step1_camera.py
```
- 브라우저 화면에서 카메라 각도를 맞춰요.
- **성공 기준**: 화면 위쪽에 `floor markers: [10, 11, 12, 13]`이 **초록색**으로 나와요.
- 4개가 다 안 잡히면: 카메라를 조금 더 높이거나 공간 가운데를 향하게 하고, 조명을 밝게 해요.

## 2. 바닥 좌표 맞추기 · `step2_calib.py`

```bash
python step2_calib.py
```
- **성공 기준**
  - `카메라 위치 (cm): x≈75, y≈-20, 높이≈150`처럼 실제 설치 위치와 비슷하게 나와요.
  - `calib_check.jpg`를 열어 보면 **노란 사각형이 공간 바닥 테두리와 겹쳐요.**
    (노트북에서 `scp 사용자이름@pinkydemo.local:~/pinky_demo_test/calib_check.jpg .`)
- 카메라 높이가 실제와 많이 다르면, `common.py`의 `CAM_HFOV_DEG`(웹캠 화각)를 상품 설명의 값으로 바꾸고 다시 실행해요.

## 3. 쓰러진 사람 · 불 · 연기 · `step3_detect.py`

```bash
python step3_detect.py          # 사람 + 불·연기
python step3_detect.py --no-fire  # 사람만 (더 빠름)
```
처음 실행할 때 모델 파일을 인터넷에서 자동으로 받아요.

**테스트 순서**
1. 사람 인쇄물을 **세워서** 공간 안에 둬요 → 초록 박스 `person`
2. 바닥에 **카메라 방향과 직각(가로)으로 눕혀요** → 빨간 박스 `FALLEN`, 아래에 위치 `(x, y)cm`
3. 3번 연속 보이면 터미널에 `[ALERT] {"type": "fallen", "x_cm": ..., "y_cm": ...}`가 나와요.
4. 불·연기 인쇄물로 같은 테스트를 해요 → `fire`, `smoke`
5. 줄자로 잰 실제 위치와 `(x, y)cm`이 **10cm 안쪽**으로 맞으면 성공이에요.

**잘 안 될 때 (`step3_detect.py` 위쪽 설정)**
| 증상 | 바꿀 값 |
|---|---|
| 너무 느려요 | `IMGSZ = 320` |
| 누웠는데 `person`으로 나와요 | `FALLEN_ANGLE`을 낮추기 (예: 45). 화면의 `ang=` 숫자를 보고 정하세요 |
| 서 있는데 `FALLEN`으로 나와요 | `FALLEN_ANGLE`을 높이기, `FALLEN_ASPECT`를 높이기 |
| 불·연기 인쇄물을 못 찾아요 | `FIRE_CONF = 0.2`로 낮추기, 인쇄물을 더 크게, 조명을 밝게 |

불·연기 모델은 Hugging Face에 공개된 `rabahdev/fire-smoke-yolov8n`(D-Fire 데이터로 학습)을 써요.
인쇄물에서 잘 안 잡히면 알려 주세요. **색으로 찾는 방식**으로 바꿔 드릴게요.

## 4. 드론 마커 추적 (손으로) · `step4_marker.py`

`drone_markers_0-3.pdf`에서 **ID 0** (한 변 5cm)을 잘라 종이 뒤에 판지를 대요.
```bash
python step4_marker.py
```
1. 마커를 손바닥에 올리고 **공간 위 약 60cm 높이**에서 천천히 움직여요.
2. 화면과 터미널에 `x, y, h(높이)`와 **가운데까지 남은 거리** `dx, dy`가 나와요.
3. **성공 기준**: 줄자로 잰 값과 **x·y는 10cm, 높이는 15cm 안쪽**으로 맞아요.
   마커를 공간 가운데 위에 두면 `dx, dy`가 0에 가까워져요.

> 이 `dx, dy`가 화요일부터 드론에게 "어느 쪽으로 얼마나 가라"고 보낼 값이에요.

---

## 파일 목록
- `common.py`: 공통 설정 (웹캠, 공간 크기, 마커 크기, 화각 등) — 숫자는 여기서 바꿔요
- `step1_camera.py` ~ `step4_marker.py`: 단계별 테스트
- `floor_markers_10-13.pdf`: 바닥 마커 (10cm, 2쪽)
- `drone_markers_0-3.pdf`: 드론 마커 (5cm). ID 0을 드론에, 나머지는 여분
