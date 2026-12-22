"""모의 로봇으로 핵심 동작 검증: python -m pytest tests -q  (또는 python tests/test_core.py)"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import JOINT_NAMES, AppConfig  # noqa: E402
from app.motion import plan_joint_segment, quintic  # noqa: E402
from app.server import create_app  # noqa: E402


def wait_until(fn, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if fn():
            return True
        time.sleep(0.05)
    return False


def test_quintic_segment():
    assert quintic(0) == 0 and quintic(1) == 1 and abs(quintic(0.5) - 0.5) < 1e-9
    seg = plan_joint_segment({"a": 0.0, "b": 0.0}, {"a": 90.0, "b": 10.0}, {"a": 90.0, "b": 90.0}, 1.0)
    assert abs(seg.duration - 1.875) < 1e-6  # 피크 속도 = 최대 속도
    assert seg.sample(0) == {"a": 0.0, "b": 0.0}
    assert seg.sample(seg.duration) == {"a": 90.0, "b": 10.0}


def test_teach_and_playback(tmp_path):
    cfg = AppConfig(mock=True, programs_dir=tmp_path, max_joint_speed=360, max_gripper_speed=400,
                    min_segment_time=0.1, approach_speed_ratio=1.0)
    app = create_app(cfg)
    with TestClient(app) as c:
        assert c.post("/api/connect", json={}).status_code == 200
        st = c.get("/api/state").json()
        assert st["connected"] and all(st["torque"].values())

        # 1) 토크 끄고 '손으로' 움직여 티칭
        assert c.post("/api/torque", json={"joints": None, "enabled": False}).status_code == 200
        assert not any(c.get("/api/state").json()["torque"].values())
        poses = [
            {"shoulder_pan": 20, "shoulder_lift": -10, "elbow_flex": 15, "wrist_flex": 5, "wrist_roll": 0, "gripper": 30},
            {"shoulder_pan": -25, "shoulder_lift": 10, "elbow_flex": -20, "wrist_flex": -5, "wrist_roll": 30, "gripper": 5},
        ]
        for pose in poses:
            for j, v in pose.items():
                assert c.post("/api/mock/hand_move", json={"joint": j, "value": v}).status_code == 200
            time.sleep(0.1)
            r = c.post("/api/program/waypoints", json={"speed": 100, "dwell": 0.2})
            assert r.status_code == 200, r.text
        prog = c.get("/api/program").json()["program"]
        assert len(prog["waypoints"]) == 2
        assert abs(prog["waypoints"][0]["joints"]["shoulder_pan"] - 20) < 0.01

        # 토크 켠 관절은 손으로 움직일 수 없음
        c.post("/api/torque", json={"joints": ["gripper"], "enabled": True})
        assert c.post("/api/mock/hand_move", json={"joint": "gripper", "value": 50}).status_code == 400

        # 2) 저장 / 불러오기
        assert c.post("/api/programs/save", json={"name": "테스트 프로그램"}).status_code == 200
        assert (tmp_path / "테스트 프로그램.json").exists()
        c.post("/api/program/new", json={})
        assert c.get("/api/program").json()["program"]["waypoints"] == []
        c.post("/api/programs/load", json={"name": "테스트 프로그램"})
        prog = c.get("/api/program").json()["program"]
        assert [w["name"] for w in prog["waypoints"]] == ["P1", "P2"]

        # 3) 재생 (토크는 자동으로 켜짐) → 마지막 포인트에 도착
        r = c.post("/api/play", json={"start_index": 0, "loops": 2})
        assert r.status_code == 200, r.text
        assert c.get("/api/state").json()["mode"] == "playing"
        assert all(c.get("/api/state").json()["torque"].values())
        assert c.post("/api/play", json={}).status_code == 400  # 재생 중 중복 재생 거부
        assert wait_until(lambda: c.get("/api/state").json()["mode"] == "idle", 20)
        pos = c.get("/api/state").json()["positions"]
        for j in JOINT_NAMES:
            assert abs(pos[j] - poses[1][j]) < 0.5, (j, pos[j])

        # 4) 일시정지 / 재개 / 정지
        c.post("/api/play", json={"loops": 0})
        time.sleep(0.2)
        c.post("/api/pause")
        st = c.get("/api/state").json()
        assert st["mode"] == "paused"
        c.post("/api/resume")
        assert c.get("/api/state").json()["mode"] == "playing"
        c.post("/api/stop")
        assert c.get("/api/state").json()["mode"] == "idle"

        # 5) 모션 중 토크 OFF → 모션 중단
        c.post("/api/play", json={"loops": 0})
        time.sleep(0.1)
        c.post("/api/torque", json={"joints": ["elbow_flex"], "enabled": False})
        assert c.get("/api/state").json()["mode"] == "idle"

        # 6) 조그 & 웨이포인트 편집
        c.post("/api/torque", json={"joints": None, "enabled": True})
        before = c.get("/api/state").json()["positions"]["shoulder_pan"]
        c.post("/api/jog", json={"joint": "shoulder_pan", "delta": 5, "speed": 100})
        assert wait_until(lambda: c.get("/api/state").json()["mode"] == "idle")
        after = c.get("/api/state").json()["positions"]["shoulder_pan"]
        assert abs(after - before - 5) < 0.5

        wp_id = prog["waypoints"][0]["id"]
        c.patch(f"/api/program/waypoints/{wp_id}", json={"name": "홈", "speed": 30, "joints": {"gripper": 77}})
        wp = c.get("/api/program").json()["program"]["waypoints"][0]
        assert wp["name"] == "홈" and wp["speed"] == 30 and wp["joints"]["gripper"] == 77
        c.post(f"/api/program/waypoints/{wp_id}/move", json={"offset": 1})
        assert c.get("/api/program").json()["program"]["waypoints"][1]["id"] == wp_id

        # 7) 소프트 리밋 클램프
        lim = c.get("/api/state").json()["limits"]["shoulder_pan"]
        c.post("/api/move", json={"joints": {"shoulder_pan": lim[1] + 100}, "speed": 100})
        assert wait_until(lambda: c.get("/api/state").json()["mode"] == "idle")
        assert c.get("/api/state").json()["positions"]["shoulder_pan"] <= lim[1] - cfg.limit_margin_deg + 0.01

        # 8) 웹소켓 상태 스트림
        with c.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            assert msg["connected"] and "program_version" in msg

        assert c.post("/api/disconnect").status_code == 200
        assert c.post("/api/play", json={}).status_code == 400


if __name__ == "__main__":
    import tempfile

    test_quintic_segment()
    with tempfile.TemporaryDirectory() as d:
        test_teach_and_playback(Path(d))
    print("OK")
