"""top 카메라 보정.

  python -m agent.calibrate capture   팔을 움직여 책상 높이를 재고 손끝 사진을 찍는다
  python -m agent.calibrate fit       points.json의 손끝 픽셀로 투영 행렬을 구한다
"""

import argparse
import json

import cv2
import numpy as np

from .arm import CONFIG, Arm, ArmError, HERE
from .vision import CALIBRATION, Cameras, crop_top, fit_projection, save

FOLDER = HERE / "calibration_images"
POINTS = FOLDER / "points.json"
# (x, y, 책상 위 높이, pitch). 투영 행렬에는 높이가 다른 점이 필요하다.
# 그리퍼 길이를 추정하려면 pitch도 달라야 한다.
TARGETS = [(210, 0, 15, 65), (290, 0, 15, 42), (290, 110, 15, 62), (210, 110, 15, 48), (250, 60, 60, 50),
           (240, 120, 110, 58), (300, 80, 110, 25), (310, 0, 110, 18), (250, 0, 110, 55), (230, -140, 110, 58),
           (270, -160, 110, 25), (250, -80, 60, 62), (270, -150, 15, 42), (200, -120, 15, 65)]


def capture(xy_probe, table_z=None):
    FOLDER.mkdir(exist_ok=True)
    arm, cameras = Arm(table_z), Cameras()  # 카메라가 정상이어야 팔을 움직인다
    try:
        arm.connect()
        arm.ready()
        arm.gripper(0)
        heights = [table_z] if table_z is not None else [arm.probe(x, y) for x, y in xy_probe]
        print("책상 높이(mm):", [round(h, 1) for h in heights])
        if max(heights) - min(heights) > 10:
            raise ArmError("책상 높이 측정값의 차이가 10 mm를 넘습니다. 물체에 닿았는지 확인하세요.")
        arm.table_z = float(np.median(heights))
        arm.floor = arm.table_z + 3
        points = []
        for number, (x, y, height, pitch) in enumerate(TARGETS):
            try:
                # 책상이 비어 있으므로 지점 사이를 바로 직선으로 잇는다.
                pose = arm.move_to(x=x, y=y, z=arm.table_z + height, pitch=float(pitch), roll=0.0, speed=0.5)
            except ArmError as error:
                print(f"{number}: 건너뜀 · {error}")
                continue
            save(FOLDER / f"{number:02d}.png", crop_top(cameras.grab()["top"]))
            points.append({"image": f"{number:02d}.png", "xyz": [round(pose[k], 2) for k in "xyz"],
                           "pitch": round(pose["pitch"], 2), "yaw": round(pose["yaw"], 2), "uv": None})
            print(number, points[-1]["xyz"], "목표와의 오차(mm)",
                  round(float(np.linalg.norm(np.array([pose[k] for k in "xyz"]) - [x, y, arm.table_z + height])), 1))
        POINTS.write_text(json.dumps({"table_z": arm.table_z, "tool_extension_mm": CONFIG["tool_extension_mm"],
                                       "points": points}, indent=1), encoding="utf-8")
        arm.ready()
        print(f"{POINTS}의 uv에 사진 속 손끝(닫힌 두 집게의 끝 중앙) 픽셀을 적고 fit을 실행하세요.")
    finally:
        cameras.close()
        arm.disconnect()


def fit():
    data = json.loads(POINTS.read_text(encoding="utf-8"))
    used = [p for p in data["points"] if p["uv"]]
    rows = np.array([[*p["uv"], *p["xyz"]] for p in used], float)
    pitch, yaw = (np.radians([p[k] for p in used]) for k in ("pitch", "yaw"))
    approach = np.column_stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
    captured = data["tool_extension_mm"]

    def lengthened(extension):
        out = rows.copy()
        out[:, 2:] += (extension - captured) * approach
        return out

    def pixel_error(extension):
        r = lengthened(extension)
        q = np.column_stack([r[:, 2:], np.ones(len(r))]) @ fit_projection(r).T
        return float(np.sqrt(np.mean(np.sum((q[:, :2] / q[:, 2:] - r[:, :2]) ** 2, axis=1))))

    lengths = np.arange(0, 61, 1.0)
    best = min(lengths, key=pixel_error)
    print("그리퍼 연장별 픽셀 오차:", {int(e): round(pixel_error(e), 2) for e in lengths[::5]})
    print(f"가장 잘 맞는 연장 {best:.0f} mm, 지금 설정 {CONFIG['tool_extension_mm']} mm")
    rows = lengthened(CONFIG["tool_extension_mm"])
    if len(rows) < 8:
        raise SystemExit("손끝 픽셀이 8개 이상 필요합니다.")

    def error_mm(P, row):
        u, v, x, y, z = row
        H = np.column_stack([P[:, 0], P[:, 1], P[:, 2] * z + P[:, 3]])
        a, b, w = np.linalg.solve(H, [u, v, 1])
        return float(np.hypot(a / w - x, b / w - y))

    # 각 점을 빼고 맞춘 뒤 그 점의 오차를 잰다.
    held_out = [error_mm(fit_projection(np.delete(rows, i, 0)), rows[i]) for i in range(len(rows))]
    print("제외 검증 오차(mm):", [round(e, 1) for e in held_out], "평균", round(float(np.mean(held_out)), 1))
    CALIBRATION.write_text(json.dumps({"table_z": data["table_z"], "projection": fit_projection(rows).tolist(),
                                       "held_out_mm": held_out}, indent=1), encoding="utf-8")
    print("저장:", CALIBRATION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["capture", "fit"])
    parser.add_argument("--probe", default="230,0;290,0", help="책상 높이를 잴 빈 지점 x,y;x,y")
    parser.add_argument("--table-z", type=float, help="지금 연장 설정으로 이미 잰 책상 높이. 주면 다시 재지 않는다")
    options = parser.parse_args()
    if options.mode == "fit":
        fit()
    else:
        capture([tuple(map(float, p.split(","))) for p in options.probe.split(";")], options.table_z)
