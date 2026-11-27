#!/usr/bin/env python3
"""
드론(ESP32, _11 펌웨어) BLE 점검 / 수평(가속도) 보정

  python drone_acc_calib.py                 # 읽기 전용: 연결 + 현재 트림 값 조회 (MSP 240)
  python drone_acc_calib.py --calib --yes   # 수평 보정 실행 (MSP 205) ← 드론에 보정값을 새로 저장함

수평 보정은 드론을 평평한 곳에 두고 움직이지 않을 때만 하세요. 이미 있던 보정값을 덮어씁니다.
"""
import argparse
import asyncio
import struct
import sys

from bleak import BleakClient, BleakScanner

CHAR_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
MSP_ACC_CALIBRATION = 205
MSP_ACC_TRIM = 240


def msp_frame(cmd: int, payload: bytes = b"") -> bytes:
    size = len(payload)
    chk = size ^ cmd
    for b in payload:
        chk ^= b
    return b"$M<" + bytes([size, cmd]) + payload + bytes([chk])


class MspReader:
    """BLE 알림 조각을 모아서 MSP 응답 프레임 ('$M>' 정상 / '$M!' 거부)을 꺼낸다."""

    def __init__(self):
        self.buf = bytearray()
        self.q: asyncio.Queue = asyncio.Queue()

    def feed(self, _sender, data: bytearray):
        self.buf += data
        while True:
            i = self.buf.find(b"$M")
            if i < 0:
                self.buf.clear()
                return
            del self.buf[:i]
            if len(self.buf) < 5:
                return
            size = self.buf[3]
            if len(self.buf) < 5 + size + 1:
                return
            frame = bytes(self.buf[:5 + size + 1])
            del self.buf[:len(frame)]
            chk = frame[3] ^ frame[4]
            for b in frame[5:-1]:
                chk ^= b
            if chk == frame[-1]:
                self.q.put_nowait((chr(frame[2]), frame[4], frame[5:-1]))   # (방향, cmd, payload)

    async def wait(self, cmd: int, timeout: float):
        end = asyncio.get_event_loop().time() + timeout
        while True:
            left = end - asyncio.get_event_loop().time()
            if left <= 0:
                return None
            try:
                d, c, p = await asyncio.wait_for(self.q.get(), left)
            except asyncio.TimeoutError:
                return None
            if c == cmd:
                return d, p


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="HMSoft")
    ap.add_argument("--scan", type=float, default=15.0)
    ap.add_argument("--calib", action="store_true", help="수평 보정 실행 (MSP 205)")
    ap.add_argument("--yes", action="store_true", help="--calib 확인")
    args = ap.parse_args()
    if args.calib and not args.yes:
        sys.exit("수평 보정은 드론의 보정값을 덮어써요. 평평한 곳에서 움직이지 않을 때만 --calib --yes 로 실행하세요.")

    dev = await BleakScanner.find_device_by_filter(
        lambda d, ad: (d.name or ad.local_name or "").startswith(args.name), timeout=args.scan)
    if dev is None:
        sys.exit("드론을 찾지 못했어요 (배터리, 다른 기기 연결 여부 확인)")
    print(f"드론: {dev.name} {dev.address}")

    rd = MspReader()
    async with BleakClient(dev.address, timeout=15.0) as cli:
        await cli.start_notify(CHAR_UUID, rd.feed)

        await cli.write_gatt_char(CHAR_UUID, msp_frame(MSP_ACC_TRIM), response=False)
        r = await rd.wait(MSP_ACC_TRIM, 3.0)
        if r is None:
            print("트림 조회: 응답 없음 (펌웨어가 _10 이전이거나 통신 문제)")
        elif r[0] != ">" or len(r[1]) < 4:
            print(f"트림 조회: 거부/이상 응답 {r}")
        else:
            tp, tr = struct.unpack("<hh", r[1][:4])
            print(f"트림 조회 OK: pitch {tp / 10:+.1f}°  roll {tr / 10:+.1f}°  → 펌웨어 _10 이상")

        if args.calib:
            print("수평 보정 시작: 드론을 움직이지 마세요... (약 1.3초)")
            await cli.write_gatt_char(CHAR_UUID, msp_frame(MSP_ACC_CALIBRATION), response=False)
            r = await rd.wait(MSP_ACC_CALIBRATION, 6.0)
            if r is None:
                print("수평 보정: 응답 없음 → _11 이전 펌웨어일 수 있어요")
            elif r[0] == ">":
                print(f"수평 보정 성공 (응답 {r[1].hex()}) → LED 깜박임이 멈추고 시동이 가능해져요")
            else:
                print(f"수평 보정 거부/실패 (이유 코드 {r[1].hex()}): 스로틀 0, 움직임 없음을 확인하고 다시 하세요")
        await cli.stop_notify(CHAR_UUID)


asyncio.run(main())
