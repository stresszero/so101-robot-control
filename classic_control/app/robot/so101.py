"""lerobot SO-101 팔로워 암 드라이버.

lerobot 의 SO101Follower 를 사용하되, 웹 서버에서 막히지 않도록
대화형 캘리브레이션(input 프롬프트)은 거치지 않고 직접 연결 절차를 밟는다.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

from .base import RobotDriver

logger = logging.getLogger(__name__)

TORQUE_REGISTER = "Torque_Enable"


class SO101Driver(RobotDriver):
    def __init__(
        self,
        port: str,
        robot_id: str = "follower",
        calibration_dir: Path | None = None,
        disable_torque_on_disconnect: bool = True,
        num_read_retries: int = 2,
    ) -> None:
        self.port = port
        self.robot_id = robot_id
        self.calibration_dir = calibration_dir
        self.disable_torque_on_disconnect = disable_torque_on_disconnect
        self.num_read_retries = num_read_retries
        self.robot = None
        self.joint_names: list[str] = []
        self._limits: dict[str, tuple[float, float]] = {}
        self._torque: dict[str, bool] = {}

    @property
    def description(self) -> str:
        return f"SO-101 follower ({self.port}, id={self.robot_id})"

    # ------------------------------------------------------------------ 연결
    def connect(self) -> None:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        cfg = SO101FollowerConfig(
            port=self.port,
            id=self.robot_id,
            calibration_dir=self.calibration_dir,
            use_degrees=True,
            disable_torque_on_disconnect=self.disable_torque_on_disconnect,
            num_read_retries=self.num_read_retries,
        )
        robot = SO101Follower(cfg)
        if not robot.calibration:
            raise RuntimeError(
                f"캘리브레이션 파일이 없습니다: {robot.calibration_fpath}\n"
                f"먼저 다음을 실행하세요: lerobot-calibrate --robot.type=so101_follower "
                f"--robot.port={self.port} --robot.id={self.robot_id}"
            )

        bus = robot.bus
        bus.connect()
        try:
            if not bus.is_calibrated:
                # 모터에 저장된 값과 파일이 다르면 파일 값을 모터에 기록 (lerobot 의 'ENTER' 선택과 동일)
                logger.info("모터의 캘리브레이션 값이 파일과 달라 파일 값을 기록합니다.")
                bus.disable_torque()
                bus.write_calibration(robot.calibration)

            # 토크를 켜기 전에 목표값 = 현재값으로 맞춰 갑작스러운 움직임을 막는다
            present = bus.sync_read("Present_Position", num_retry=self.num_read_retries)
            bus.sync_write("Goal_Position", present)
            # PID, 운전 모드, 그리퍼 보호 설정 (끝나면 토크가 켜짐)
            robot.configure()
            present = bus.sync_read("Present_Position", num_retry=self.num_read_retries)
            bus.sync_write("Goal_Position", present)
        except Exception:
            try:
                bus.disconnect(disable_torque=False)
            except Exception:  # noqa: BLE001
                pass
            raise

        self.robot = robot
        self.joint_names = list(bus.motors)
        self._limits = self._compute_limits(robot)
        self._torque = {name: True for name in self.joint_names}
        try:
            self._torque = self.read_torque()
        except Exception:  # noqa: BLE001
            logger.warning("토크 상태를 읽지 못했습니다. 켜진 것으로 간주합니다.")

    def disconnect(self) -> None:
        if self.robot is None:
            return
        try:
            self.robot.bus.disconnect(self.disable_torque_on_disconnect)
        finally:
            self.robot = None

    @property
    def is_connected(self) -> bool:
        return self.robot is not None and self.robot.bus.is_connected

    # --------------------------------------------------------------- 입출력
    def read_positions(self) -> dict[str, float]:
        values = self.robot.bus.sync_read("Present_Position", num_retry=self.num_read_retries)
        return {k: float(v) for k, v in values.items()}

    def write_goals(self, goals: dict[str, float]) -> None:
        if goals:
            self.robot.bus.sync_write("Goal_Position", goals)

    def set_torque(self, joints: Iterable[str], enabled: bool) -> None:
        joints = [j for j in joints if j in self.joint_names]
        if not joints:
            return
        bus = self.robot.bus
        if enabled:
            present = bus.sync_read("Present_Position", joints, num_retry=self.num_read_retries)
            bus.sync_write("Goal_Position", present)
            bus.enable_torque(joints, num_retry=2)
        else:
            bus.disable_torque(joints, num_retry=2)
        for j in joints:
            self._torque[j] = enabled

    def read_torque(self) -> dict[str, bool]:
        values = self.robot.bus.sync_read(TORQUE_REGISTER, num_retry=self.num_read_retries)
        return {k: bool(v) for k, v in values.items()}

    def joint_limits(self) -> dict[str, tuple[float, float]]:
        return dict(self._limits)

    # ------------------------------------------------------------- 내부 계산
    @staticmethod
    def _compute_limits(robot) -> dict[str, tuple[float, float]]:
        """캘리브레이션 range_min/max(raw step)를 lerobot DEGREES 정규화와 같은 식으로 도 단위로 변환."""
        from lerobot.motors import MotorNormMode

        bus = robot.bus
        limits: dict[str, tuple[float, float]] = {}
        for name, motor in bus.motors.items():
            cal = robot.calibration[name]
            if motor.norm_mode is MotorNormMode.DEGREES:
                try:
                    max_res = bus.model_resolution_table[motor.model] - 1
                except Exception:  # noqa: BLE001
                    max_res = 4095
                mid = (cal.range_min + cal.range_max) / 2
                lo = (cal.range_min - mid) * 360 / max_res
                hi = (cal.range_max - mid) * 360 / max_res
                limits[name] = (lo, hi)
            elif motor.norm_mode is MotorNormMode.RANGE_0_100:
                limits[name] = (0.0, 100.0)
            else:
                limits[name] = (-100.0, 100.0)
        return limits
