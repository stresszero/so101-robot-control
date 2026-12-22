"""카메라 두 대와 top 카메라의 픽셀-로봇 좌표 변환."""

import base64
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .arm import CONFIG, HERE, require_config

CALIBRATION = HERE / "calibration.json"
MJPG = cv2.VideoWriter_fourcc(*"MJPG")
BACKEND = {"win32": cv2.CAP_DSHOW, "linux": cv2.CAP_V4L2}.get(sys.platform, cv2.CAP_ANY)


class Cameras:
    def __init__(self):
        require_config("cameras", "top_crop")
        self.reopened = 0
        self._open()
        self.grab()

    def _open(self):
        self.caps, self.frames, self.threads, self.running = {}, {}, [], True
        for role, index in CONFIG["cameras"].items():
            # 압축(MJPG)은 여는 순간에 함께 지정해야 적용된다. 연 뒤에 set()으로 바꾸면 비압축으로 남아
            # 두 카메라와 팔이 함께 쓰는 USB 2.0 허브가 넘친다.
            cap = cv2.VideoCapture(index, BACKEND, [
                cv2.CAP_PROP_FOURCC, MJPG, cv2.CAP_PROP_FRAME_WIDTH, 1280,
                cv2.CAP_PROP_FRAME_HEIGHT, 720, cv2.CAP_PROP_FPS, 30])
            if not cap.isOpened():
                self.close()
                raise RuntimeError(f"{role} 카메라({index}번)를 열 수 없습니다. 다른 앱이 쓰는지 확인하세요.")
            if int(cap.get(cv2.CAP_PROP_FOURCC)) != MJPG:
                print(f"    주의: {role} 카메라가 압축 영상을 쓰지 않습니다. 화면이 끊길 수 있습니다.")
            self.caps[role] = cap
        self.threads = [threading.Thread(target=self._loop, args=(role,), daemon=True) for role in self.caps]
        for thread in self.threads:
            thread.start()
        time.sleep(1.5)  # 자동 노출이 안정될 시간

    def _loop(self, role):
        while self.running:
            ok, frame = self.caps[role].read()
            if ok:
                self.frames[role] = (time.monotonic(), frame)
            else:
                time.sleep(0.05)

    def grab(self) -> dict[str, np.ndarray]:
        """호출한 뒤에 찍힌 프레임만 돌려준다.

        이 카메라는 가끔 실행 중에도 검은 프레임만 보내기 시작한다. 다시 열면 돌아온다.
        """
        for attempt in range(5):
            try:
                if not self.running:  # 앞에서 닫혔으면 다시 연다
                    self._open()
                return self._grab()
            except RuntimeError as error:
                self.close()
                if attempt == 4:
                    raise
                self.reopened += 1
                print(f"    카메라를 다시 엽니다: {error}")
                time.sleep(1 + attempt)

    def _grab(self) -> dict[str, np.ndarray]:
        asked = time.monotonic() + 0.1
        while time.monotonic() < asked + 3:
            if all(role in self.frames and self.frames[role][0] > asked for role in self.caps):
                images = {role: self.frames[role][1].copy() for role in self.caps}
                black = [role for role, image in images.items() if image.mean() < 8]
                if black:
                    raise RuntimeError(f"검은 화면만 들어옵니다: {', '.join(black)}")
                return images
            time.sleep(0.02)
        raise RuntimeError("카메라 영상이 갱신되지 않습니다.")

    def close(self):
        self.running = False
        for thread in self.threads:
            thread.join(1)
        for cap in self.caps.values():
            cap.release()


def fit_projection(points: np.ndarray) -> np.ndarray:
    """[u, v, x, y, z] 행들로 3x4 투영 행렬을 구한다(정규화 DLT)."""
    uv, xyz = points[:, :2], points[:, 2:]

    def normalizer(p):
        d = p.shape[1]
        center, scale = p.mean(0), np.sqrt(d) / np.linalg.norm(p - p.mean(0), axis=1).mean()
        T = np.eye(d + 1)
        T[:d, :d] *= scale
        T[:d, d] = -scale * center
        return T

    A, B = normalizer(uv), normalizer(xyz)
    rows = []
    for (u, v), p in zip(uv, xyz):
        u, v, _ = A @ [u, v, 1]
        X = B @ [*p, 1]
        rows += [[*X, 0, 0, 0, 0, *(-u * X)], [0, 0, 0, 0, *X, *(-v * X)]]
    P = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 4)
    return np.linalg.inv(A) @ P @ B


class TableView:
    """top 영상의 픽셀은 잘라낸 영상 기준이다. 모델도 같은 영상을 본다."""

    def __init__(self):
        if not CALIBRATION.exists():
            raise SystemExit("top 카메라 보정이 없습니다. python -m agent.calibrate capture 부터 실행하세요.")
        data = json.loads(CALIBRATION.read_text(encoding="utf-8"))
        self.P, self.table_z = np.array(data["projection"]), float(data["table_z"])

    def project(self, x, y, z) -> tuple[float, float]:
        u, v, w = self.P @ [x, y, z, 1]
        return u / w, v / w

    def locate(self, u, v, height=0.0) -> tuple[float, float]:
        """책상에서 height(mm) 위 평면 위의 x, y."""
        z = self.table_z + height
        H = np.column_stack([self.P[:, 0], self.P[:, 1], self.P[:, 2] * z + self.P[:, 3]])
        x, y, w = np.linalg.solve(H, [u, v, 1])
        return x / w, y / w

    def annotate(self, image, pose) -> np.ndarray:
        """책상 위 50 mm 격자와 손끝 바로 아래 지점을 그린다."""
        out = image.copy()
        z = self.table_z
        for x in range(100, 401, 50):
            for y in range(-300, 201, 50):
                p = tuple(int(round(c)) for c in self.project(x, y, z))
                if 0 <= p[0] < out.shape[1] and 0 <= p[1] < out.shape[0]:
                    cv2.circle(out, p, 2, (0, 0, 255), -1)
                    if x % 100 == 0 and y % 100 == 0:
                        cv2.putText(out, f"{x},{y}", (p[0] + 4, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 200), 1)
        below = tuple(int(round(c)) for c in self.project(pose["x"], pose["y"], z))
        cv2.drawMarker(out, below, (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
        return out


def crop_top(image):
    x0, y0, x1, y1 = CONFIG["top_crop"]
    return image[y0:y1, x0:x1]


def data_url(image, quality=88) -> str:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def save(path: Path, image) -> None:
    # cv2.imwrite는 Windows에서 한글 경로를 처리하지 못한다.
    path.write_bytes(cv2.imencode(path.suffix, image)[1].tobytes())
