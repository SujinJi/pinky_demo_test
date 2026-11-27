#!/usr/bin/env python3
"""
핑키 드론 키보드 조종 테스트 (노트북 터미널용, BLE)

드론 펌웨어(_11/_13)는 HM-10 흉내 BLE(이름 HMSoft-XXXX, 서비스 FFE0 / 특성 FFE1)로
MSP v1 RAW_RC(cmd 200: roll, pitch, yaw, throttle, 1000~2000)를 받는다.
이 프로그램은 그 신호를 초당 25번 보낸다. 신호가 0.5초 끊기면 드론이 스스로 모터를 끈다.

실행:
    source ~/venv_demo/bin/activate
    python ble_keyboard.py                 # 기본: 최대 스로틀 180
    python ble_keyboard.py --max 170       # 최대 스로틀을 더 낮게

키:
    ↑ / ↓        스로틀 +5 / -5   (0 ~ --max)
    W / S        앞 / 뒤로 기울이기   (누르고 있는 동안만, 떼면 수평으로 돌아감)
    A / D        왼쪽 / 오른쪽으로 기울이기
    Q / E        왼쪽 / 오른쪽으로 돌기 (한 번 누를 때마다 조금씩)
    L            천천히 착륙 (2초 동안 스로틀을 0으로)
    스페이스바   즉시 정지 (모터 끔)
    Esc          스로틀 0으로 만들고 끝내기
"""
import argparse
import asyncio
import curses
import struct
import time

from bleak import BleakClient, BleakScanner

CHAR_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
SEND_HZ = 25
HOLD_S = 0.6          # 키를 누르고 있다고 보는 시간 (키 반복 지연을 덮을 만큼)
YAW_STEP = 40         # Q/E 한 번에 바뀌는 요 값 (40us ≈ 10°)
LAND_S = 2.0


def msp_frame(cmd: int, payload: bytes) -> bytes:
    size = len(payload)
    chk = size ^ cmd
    for b in payload:
        chk ^= b
    return b"$M<" + bytes([size, cmd]) + payload + bytes([chk])


def raw_rc(roll: int, pitch: int, yaw: int, thr_units: float) -> bytes:
    """roll/pitch/yaw: 1000~2000, thr_units: 드론 내부 스로틀 0~250 (BOOT 시험의 testThr와 같은 단위)."""
    thr_us = int(round(1000 + max(0.0, min(250.0, thr_units)) * 4))
    vals = [max(1000, min(2000, int(v))) for v in (roll, pitch, yaw, thr_us)]
    return msp_frame(200, struct.pack("<4H", *vals))


async def find_drone(name_prefix: str, timeout: float):
    return await BleakScanner.find_device_by_filter(
        lambda d, ad: (d.name or ad.local_name or "").startswith(name_prefix), timeout=timeout)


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

    show([f"드론 찾는 중... (이름이 '{args.name}'로 시작하는 BLE 기기, 최대 {args.scan:.0f}초)",
          "드론 배터리를 연결해 두세요."])
    dev = await find_drone(args.name, args.scan)
    if dev is None:
        show(["드론을 찾지 못했어요.",
              "- 드론 배터리가 연결돼 있나요?  - 노트북 블루투스가 켜져 있나요?",
              "- 휴대폰 앱 등 다른 기기가 드론에 연결돼 있지 않나요?",
              "", "아무 키나 누르면 끝나요."])
        stdscr.nodelay(False)
        stdscr.getch()
        return

    state = {"thr": 0.0, "yaw": 1500, "sent": 0, "msg": "연결 중..."}
    tilt_until = {"w": 0.0, "s": 0.0, "a": 0.0, "d": 0.0}
    period = 1.0 / SEND_HZ
    quit_req = False
    tries = 0

    while not quit_req:
        disconnected = asyncio.Event()
        client = BleakClient(dev.address, disconnected_callback=lambda c: disconnected.set(), timeout=15.0)
        try:
            tries += 1
            show([f"드론 {dev.name} ({dev.address})에 연결 중... ({tries}번째)", "", "Esc: 끝내기"])
            await client.connect()
        except Exception as e:  # noqa: BLE001
            show([f"연결 실패 ({tries}번째): {e}", "2초 뒤 다시 시도해요.  Esc: 끝내기"])
            if await wait_or_esc(stdscr, 2.0):
                return
            continue

        state["thr"], state["yaw"] = 0.0, 1500           # (재)연결 직후에는 항상 스로틀 0부터
        landing_from = None
        state["msg"] = "연결됨. ↑ 키로 스로틀을 조금씩 올려 보세요."
        try:
            while not quit_req:
                t0 = time.monotonic()
                thr, yaw, msg = state["thr"], state["yaw"], state["msg"]

                # ---- 키 읽기 (쌓인 키 모두) ----
                while True:
                    k = stdscr.getch()
                    if k == -1:
                        break
                    if k == ord(" "):
                        thr, landing_from, yaw = 0.0, None, 1500
                        for key in tilt_until:
                            tilt_until[key] = 0.0
                        msg = "!! 즉시 정지 (스로틀 0)"
                    elif k == 27:                       # Esc
                        quit_req = True
                    elif k == curses.KEY_UP:
                        landing_from = None
                        thr = min(args.max, thr + 5)
                        msg = f"스로틀 {thr:.0f}" + ("  (최대값)" if thr >= args.max else "")
                    elif k == curses.KEY_DOWN:
                        landing_from = None
                        thr = max(0.0, thr - 5)
                        msg = f"스로틀 {thr:.0f}"
                    elif k in (ord("l"), ord("L")):
                        landing_from = (t0, thr)
                        msg = "착륙 중..."
                    elif k in (ord("q"), ord("Q")):
                        yaw = max(1000, yaw - YAW_STEP)
                    elif k in (ord("e"), ord("E")):
                        yaw = min(2000, yaw + YAW_STEP)
                    else:
                        ch = chr(k).lower() if 0 <= k < 256 else ""
                        if ch in tilt_until:
                            tilt_until[ch] = t0 + HOLD_S

                # ---- 착륙 램프 ----
                if landing_from is not None:
                    ts, th0 = landing_from
                    f = (t0 - ts) / LAND_S
                    thr = th0 * max(0.0, 1.0 - f)
                    if f >= 1.0:
                        thr, landing_from = 0.0, None
                        msg = "착륙 완료 (스로틀 0)"

                # ---- 기울기 (누르고 있는 동안만) ----
                pitch = 1500 + args.tilt * ((t0 < tilt_until["w"]) - (t0 < tilt_until["s"]))
                roll = 1500 + args.tilt * ((t0 < tilt_until["d"]) - (t0 < tilt_until["a"]))
                if thr < 10:                             # 지상에서는 기울기 중립
                    pitch = roll = 1500

                if disconnected.is_set():
                    state["msg"] = "!! BLE 연결이 끊겼어요 → 드론은 스스로 모터를 꺼요. 다시 연결합니다..."
                    break
                try:
                    await client.write_gatt_char(CHAR_UUID, raw_rc(roll, pitch, yaw, thr), response=False)
                    state["sent"] += 1
                except Exception as e:  # noqa: BLE001
                    msg = f"!! 보내기 실패: {e}"

                state["thr"], state["yaw"], state["msg"] = thr, yaw, msg
                dirs = []
                if pitch > 1500: dirs.append("앞")
                if pitch < 1500: dirs.append("뒤")
                if roll < 1500: dirs.append("왼쪽")
                if roll > 1500: dirs.append("오른쪽")
                bar = "#" * int(thr / 5)
                show([
                    f"드론: {dev.name} ({dev.address})   보낸 신호: {state['sent']}   연결 시도: {tries}",
                    "",
                    f"스로틀  {thr:5.0f} / 최대 {args.max}   [{bar:<{int(args.max / 5)}}]",
                    f"기울기  {'·'.join(dirs) if dirs else '수평'}   (roll {roll}, pitch {pitch})",
                    f"요      {yaw}",
                    "",
                    f"> {msg}",
                    "",
                    "↑/↓ 스로틀 ±5   W/S 앞뒤   A/D 좌우   Q/E 회전",
                    "L 천천히 착륙   스페이스 즉시 정지   Esc 끝내기",
                ])
                await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))

            # ---- 끝내기: 스로틀 0을 잠깐 보내기 ----
            if quit_req and not disconnected.is_set():
                for _ in range(10):
                    try:
                        await client.write_gatt_char(CHAR_UUID, raw_rc(1500, 1500, 1500, 0), response=False)
                    except Exception:  # noqa: BLE001
                        break
                    await asyncio.sleep(period)
        finally:
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001
                pass
        if not quit_req:
            if await wait_or_esc(stdscr, 1.0):
                return


async def wait_or_esc(stdscr, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if stdscr.getch() == 27:
            return True
        await asyncio.sleep(0.05)
    return False


def main():
    ap = argparse.ArgumentParser(description="핑키 드론 키보드 조종 테스트 (BLE)")
    ap.add_argument("--max", type=int, default=180, help="최대 스로틀 (0~250, 기본 180)")
    ap.add_argument("--tilt", type=int, default=100,
                    help="W/A/S/D 기울기 크기 (us, 100 ≈ 3°, 기본 100)")
    ap.add_argument("--name", default="HMSoft", help="드론 BLE 이름 앞부분 (기본 HMSoft)")
    ap.add_argument("--scan", type=float, default=10.0, help="찾는 시간(초)")
    args = ap.parse_args()
    args.max = max(0, min(250, args.max))
    args.tilt = max(0, min(300, args.tilt))
    try:
        curses.wrapper(lambda scr: asyncio.run(run(scr, args)))
    except KeyboardInterrupt:
        pass
    print("끝. (드론은 신호가 끊기면 0.5초 뒤 모터를 꺼요)")


if __name__ == "__main__":
    main()
