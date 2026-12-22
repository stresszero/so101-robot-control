"""팔을 움직이지 않고 설치와 설정을 점검한다.

  python -m agent.check             패키지, 포트, 설정, 키 유무
  python -m agent.check --cameras   연결된 카메라마다 사진을 찍어 번호를 확인한다 (웹캠도 켜진다)
  python -m agent.check --robot     관절값만 읽는다. 그리퍼를 손으로 여닫으며 방향을 확인한다
"""

import argparse
import importlib.metadata
import os
import time

import cv2
from dotenv import load_dotenv
from serial.tools import list_ports

from .arm import CONFIG, CONFIG_FILE, HERE, require_config
from .reader import PositionReader
from .vision import BACKEND, CALIBRATION, save


def basics():
    for name in ("lerobot", "numpy", "opencv-python-headless"):
        try:
            print(f"{name}: {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"{name}: 없음")
    print("시리얼 포트:", [p.device for p in list_ports.comports()] or "없음")
    print("config.json:", "있음" if CONFIG_FILE.exists() else "없음 (config.example.json을 복사하세요)")
    print("top 카메라 보정:", "있음" if CALIBRATION.exists() else "없음 (agent.calibrate 실행 필요)")
    load_dotenv(HERE.parent / ".env", override=False)
    print("OPENAI_API_KEY:", "있음" if os.environ.get("OPENAI_API_KEY") else "없음")


def cameras(count=5):
    folder = HERE / "check_images"
    folder.mkdir(exist_ok=True)
    for index in range(count):
        cap = cv2.VideoCapture(index, BACKEND)
        frame = None
        for _ in range(20 if cap.isOpened() else 0):  # 자동 노출이 안정될 때까지 버린다
            ok, image = cap.read()
            frame = image if ok else frame
        cap.release()
        if frame is None:
            print(f"카메라 {index}: 없음")
        else:
            save(folder / f"camera_{index}.jpg", frame)
            print(f"카메라 {index}: {folder / f'camera_{index}.jpg'}")


def robot(seconds=15):
    require_config("port")
    reader = PositionReader(CONFIG["port"], CONFIG["robot_id"])
    reader.connect()
    try:
        print("토크:", reader.bus.sync_read("Torque_Enable", normalize=False, num_retry=5))
        end = time.time() + seconds
        while time.time() < end:
            now = reader.bus.sync_read("Present_Position", num_retry=5)
            print({name: round(float(value), 1) for name, value in now.items()})
            time.sleep(1)
    finally:
        reader.bus.disconnect(disable_torque=False)
    print("그리퍼를 닫았을 때 값이 0에 가까우면 gripper_closed_at은 0, 100에 가까우면 100입니다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--robot", action="store_true")
    options = parser.parse_args()
    basics()
    if options.cameras:
        cameras()
    if options.robot:
        robot()
