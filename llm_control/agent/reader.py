"""SO-101 모터 버스 연결. 연결만으로는 토크나 목표 위치를 쓰지 않는다."""

from pathlib import Path


class PositionReader:
    def __init__(self, port: str, robot_id: str, calibration_dir: Path | None = None):
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError as error:
            raise SystemExit("lerobot이 없습니다. pip install -r requirements-robot.txt") from error
        robot = SO101Follower(SO101FollowerConfig(
            port=port, id=robot_id, calibration_dir=calibration_dir, use_degrees=True,
            disable_torque_on_disconnect=False))
        self.bus, calibration = robot.bus, robot.calibration
        if set(calibration) != set(self.bus.motors) or any(
            calibration[name].range_min >= calibration[name].range_max or calibration[name].id != motor.id
            for name, motor in self.bus.motors.items()
        ):
            raise SystemExit(f"팔로워 캘리브레이션이 없거나 잘못되었습니다: {robot.calibration_fpath}\n"
                             f"lerobot-calibrate --robot.type=so101_follower --robot.port={port} --robot.id={robot_id}")

    def connect(self) -> None:
        # SO101Follower.connect()는 모터 설정을 바꾸고 토크를 켜므로 버스만 연다.
        self.bus.connect()
        if not self.bus.is_calibrated:
            self.bus.disconnect(disable_torque=False)
            raise RuntimeError("모터의 캘리브레이션이 파일과 다릅니다. robot_id를 확인하거나 다시 캘리브레이션하세요.")
