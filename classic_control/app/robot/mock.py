"""하드웨어 없이 시험하기 위한 모의 SO-101 드라이버.

- 토크 ON 관절: 목표값을 향해 최대 속도로 따라간다.
- 토크 OFF 관절: 제자리에 있고, 웹 UI 의 '손으로 움직이기' 슬라이더(hand_move)로 값을 바꿀 수 있다.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path

from ..config import JOINT_NAMES
from .base import RobotDriver

DEFAULT_LIMITS = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-95.0, 95.0),
    "wrist_flex": (-100.0, 100.0),
    "wrist_roll": (-180.0, 180.0),
    "gripper": (0.0, 100.0),
}


def _limits_from_calibration(path: Path) -> dict[str, tuple[float, float]] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    limits = {}
    for name in JOINT_NAMES:
        if name not in data:
            return None
        if name == "gripper":
            limits[name] = (0.0, 100.0)
            continue
        lo, hi = data[name]["range_min"], data[name]["range_max"]
        mid = (lo + hi) / 2
        limits[name] = ((lo - mid) * 360 / 4095, (hi - mid) * 360 / 4095)
    return limits


class MockDriver(RobotDriver):
    def __init__(self, calibration_file: Path | None = None, sim_speed: float = 400.0) -> None:
        self.joint_names = list(JOINT_NAMES)
        self._limits = (calibration_file and _limits_from_calibration(calibration_file)) or dict(DEFAULT_LIMITS)
        self._connected = False
        self._sim_speed = sim_speed
        self._pos = {n: 0.0 for n in self.joint_names}
        self._pos["gripper"] = 10.0
        self._goal = dict(self._pos)
        self._torque = {n: True for n in self.joint_names}
        self._last = time.perf_counter()

    @property
    def description(self) -> str:
        return "모의 로봇 (Mock)"

    def connect(self) -> None:
        self._connected = True
        self._goal = dict(self._pos)
        self._torque = {n: True for n in self.joint_names}
        self._last = time.perf_counter()

    def disconnect(self) -> None:
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def _step(self) -> None:
        now = time.perf_counter()
        dt = min(now - self._last, 0.2)
        self._last = now
        max_step = self._sim_speed * dt
        for n in self.joint_names:
            if not self._torque[n]:
                continue
            err = self._goal[n] - self._pos[n]
            self._pos[n] += max(-max_step, min(max_step, err))

    def read_positions(self) -> dict[str, float]:
        self._step()
        return dict(self._pos)

    def write_goals(self, goals: dict[str, float]) -> None:
        for n, v in goals.items():
            lo, hi = self._limits[n]
            self._goal[n] = min(hi, max(lo, float(v)))

    def set_torque(self, joints: Iterable[str], enabled: bool) -> None:
        for j in joints:
            if j in self._torque:
                if enabled:
                    self._goal[j] = self._pos[j]
                self._torque[j] = enabled

    def read_torque(self) -> dict[str, bool]:
        return dict(self._torque)

    def joint_limits(self) -> dict[str, tuple[float, float]]:
        return dict(self._limits)

    # ---- 모의 전용: 손으로 움직이는 것을 흉내 (토크 OFF 관절만)
    def hand_move(self, joint: str, value: float) -> None:
        if joint not in self._pos:
            raise KeyError(joint)
        if self._torque[joint]:
            raise RuntimeError("토크가 켜진 관절은 손으로 움직일 수 없습니다.")
        lo, hi = self._limits[joint]
        self._pos[joint] = min(hi, max(lo, float(value)))
        self._goal[joint] = self._pos[joint]
