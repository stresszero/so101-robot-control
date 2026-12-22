"""SO-101 관절 공간 티칭 & 재생 웹 서버 실행.

예)
    python run.py                  # 실제 로봇 (id=follower)
    python run.py --mock           # 하드웨어 없이 모의 로봇으로 실행
    python run.py --port COM3 --robot-id follower --auto-connect
그 다음 브라우저에서 http://127.0.0.1:8000 접속.
"""

from __future__ import annotations

import argparse
import logging
import webbrowser
from pathlib import Path

import uvicorn

from app.config import DEFAULT_PORT, AppConfig
from app.server import create_app


def parse_args() -> AppConfig:
    p = argparse.ArgumentParser(description="SO-101 관절 공간 티칭 & 재생")
    p.add_argument("--port", default=DEFAULT_PORT, help="팔로워 암 시리얼 포트 (기본 %(default)s)")
    p.add_argument("--robot-id", default="follower", help="lerobot 캘리브레이션 id (기본 follower)")
    p.add_argument("--calibration-dir", type=Path, default=None, help="캘리브레이션 폴더 (기본: lerobot 기본 경로)")
    p.add_argument("--mock", action="store_true", help="모의 로봇 사용 (하드웨어 불필요)")
    p.add_argument("--auto-connect", action="store_true", help="서버 시작 시 로봇 자동 연결")
    p.add_argument(
        "--keep-torque-on-disconnect",
        action="store_true",
        help="연결 해제/종료 시 토크를 끄지 않음 (기본은 끔: 팔이 처질 수 있으니 잡고 해제하세요)",
    )
    p.add_argument("--host", default="127.0.0.1", help="웹 서버 주소 (다른 PC 접속 허용: 0.0.0.0)")
    p.add_argument("--http-port", type=int, default=8000)
    p.add_argument("--max-speed", type=float, default=90.0, help="속도 100%% 일 때 관절 최대 속도 (deg/s)")
    p.add_argument("--control-hz", type=float, default=50.0, help="제어 루프 주기 (Hz)")
    p.add_argument("--no-browser", action="store_true", help="브라우저 자동 열기 안 함")
    p.add_argument("--no-kinematics", action="store_true", help="기구학(직교 좌표) 기능 끄기")
    p.add_argument("--kinematics-file", type=Path, default=None,
                   help="기구학 설정 파일 (기본: kinematics.json, 없으면 생성)")
    a = p.parse_args()

    cfg = AppConfig(
        port=a.port,
        robot_id=a.robot_id,
        calibration_dir=a.calibration_dir,
        mock=a.mock,
        auto_connect=a.auto_connect,
        disable_torque_on_disconnect=not a.keep_torque_on_disconnect,
        host=a.host,
        http_port=a.http_port,
        max_joint_speed=a.max_speed,
        control_hz=a.control_hz,
        enable_kinematics=not a.no_kinematics,
    )
    if a.kinematics_file:
        cfg.kinematics_file = a.kinematics_file
    cfg.open_browser = not a.no_browser  # type: ignore[attr-defined]
    return cfg


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = parse_args()
    app = create_app(cfg)
    url = f"http://{'127.0.0.1' if cfg.host in ('0.0.0.0', '::') else cfg.host}:{cfg.http_port}"
    print(f"\n  SO-101 Joint Teaching  →  {url}   ({'모의 로봇' if cfg.mock else f'포트 {cfg.port}'})\n")
    if getattr(cfg, "open_browser", False):
        import threading

        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=cfg.host, port=cfg.http_port, log_level="warning")


if __name__ == "__main__":
    main()
