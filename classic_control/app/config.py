"""전역 설정과 관절 정의."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PORT = "COM3" if sys.platform == "win32" else "/dev/ttyACM0"

# SO-101 관절 이름 (lerobot 모터 이름과 동일, 모터 ID 1~6 순서)
JOINT_NAMES: list[str] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

JOINT_LABELS: dict[str, str] = {
    "shoulder_pan": "베이스 회전 (1)",
    "shoulder_lift": "숄더 (2)",
    "elbow_flex": "엘보 (3)",
    "wrist_flex": "손목 굽힘 (4)",
    "wrist_roll": "손목 회전 (5)",
    "gripper": "그리퍼 (6)",
}

# 몸체 관절은 도(deg), 그리퍼는 0~100 %(열림 정도)
JOINT_UNITS: dict[str, str] = {name: "deg" for name in JOINT_NAMES} | {"gripper": "%"}


@dataclass
class AppConfig:
    # 로봇 연결
    port: str = DEFAULT_PORT
    robot_id: str = "follower"
    calibration_dir: Path | None = None  # None 이면 lerobot 기본 경로 사용
    mock: bool = False
    auto_connect: bool = False
    disable_torque_on_disconnect: bool = True

    # 웹 서버
    host: str = "127.0.0.1"
    http_port: int = 8000

    # 제어 루프
    control_hz: float = 50.0
    state_push_hz: float = 20.0

    # 속도 제한: 웨이포인트 속도 100 % 일 때의 관절 최대 속도
    max_joint_speed: float = 90.0  # deg/s (몸체 관절)
    max_gripper_speed: float = 120.0  # %/s
    # 재생 시작 시 현재 위치 → 첫 포인트로 접근하는 속도 상한 (비율)
    approach_speed_ratio: float = 0.3
    # 세그먼트 최소 이동 시간 (s)
    min_segment_time: float = 0.3

    # 소프트 리밋: 캘리브레이션 범위 안쪽으로 둘 여유 (deg)
    limit_margin_deg: float = 2.0

    # 연속 통신 오류가 이 횟수를 넘으면 모션을 중단하고 오류 상태로 전환
    max_consecutive_errors: int = 10

    programs_dir: Path = field(default_factory=lambda: BASE_DIR / "programs")

    # 기구학 (직교 좌표 제어). 설정 파일이 없으면 기본값으로 만들어진다.
    enable_kinematics: bool = True
    kinematics_file: Path = field(default_factory=lambda: BASE_DIR / "kinematics.json")

    def max_speeds(self) -> dict[str, float]:
        return {
            name: (self.max_gripper_speed if name == "gripper" else self.max_joint_speed)
            for name in JOINT_NAMES
        }
