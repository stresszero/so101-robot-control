"""기구학(FK/IK), 직선 경로 계획, 직교 제어 API 검증 (모의 로봇)."""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import JOINT_NAMES, AppConfig  # noqa: E402
from app.kinematics import SO101Kinematics  # noqa: E402
from app.motion import LinearPlanner, PlanningError  # noqa: E402
from app.server import create_app  # noqa: E402

ZERO = {j: 0.0 for j in JOINT_NAMES}
COMFY = {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 45.0, "wrist_flex": 20.0,
         "wrist_roll": 0.0, "gripper": 10.0}


def test_fk_reference_poses():
    k = SO101Kinematics()
    p = k.pose(ZERO)  # 기준값: [0.39136, -0.00001, 0.22647] m
    assert abs(p["x"] - 391.36) < 0.01 and abs(p["y"]) < 0.02 and abs(p["z"] - 226.47) < 0.01
    assert abs(p["pitch"]) < 1e-6
    p = k.pose(COMFY)  # 기준값: [0.29475, -0.00001, 0.1004]
    assert abs(p["x"] - 294.75) < 0.01 and abs(p["z"] - 100.40) < 0.01
    assert abs(p["pitch"] - 35.0) < 1e-6  # -30 + 45 + 20
    # 피치는 수직 아래(90°)를 지나도 연속
    assert abs(k.pose({**COMFY, "wrist_flex": 90})["pitch"] - 105.0) < 1e-6


def test_ik_round_trip():
    k = SO101Kinematics()
    rng = random.Random(1)
    for _ in range(100):
        q = {j: rng.uniform(-60, 60) for j in JOINT_NAMES if j != "gripper"}
        target = k.pose(q)
        seed = {j: v + rng.uniform(-15, 15) for j, v in q.items()}
        seed["wrist_roll"] = q["wrist_roll"]
        sol, info = k.ik(target, seed)
        assert info["converged"], info
        p = k.pose(sol)
        assert math.dist((p["x"], p["y"], p["z"]), (target["x"], target["y"], target["z"])) < 1.0


def test_linear_path_is_straight():
    k = SO101Kinematics()
    planner = LinearPlanner(k, {j: 90.0 for j in JOINT_NAMES})
    q0 = dict(COMFY)
    p0 = k.pose(q0)
    target = {**p0, "x": p0["x"] - 60, "y": p0["y"] + 40, "z": p0["z"] + 30}
    seg = planner.plan_to_pose(q0, target, 0.5)
    a = (p0["x"], p0["y"], p0["z"])
    b = (target["x"], target["y"], target["z"])
    L = math.dist(a, b)
    for i in range(21):
        q = seg.sample(seg.duration * i / 20)
        p = k.pose(q)
        # 직선 위 거리 (점-직선 거리)
        ap = [p["x"] - a[0], p["y"] - a[1], p["z"] - a[2]]
        ab = [(b[n] - a[n]) / L for n in range(3)]
        t = sum(ap[n] * ab[n] for n in range(3))
        d = math.sqrt(max(0.0, sum(v * v for v in ap) - t * t))
        assert d < 1.0, d
        assert abs(p["pitch"] - p0["pitch"]) < 1.0
    end = k.pose(seg.end)
    assert math.dist((end["x"], end["y"], end["z"]), b) < 1.0

    # 티칭 관절값으로의 MoveL 은 끝 관절값이 정확히 일치
    q1 = {**COMFY, "shoulder_pan": 25.0, "elbow_flex": 30.0, "gripper": 50.0}
    seg = planner.plan_to_joints(q0, q1, 0.5)
    for j in JOINT_NAMES:
        assert abs(seg.end[j] - q1[j]) < 1e-6

    # 도달 불가 / 바닥 아래 목표는 거부
    for bad in ({**p0, "x": 600.0}, {**p0, "z": -50.0}):
        try:
            planner.plan_to_pose(q0, bad, 0.5)
        except PlanningError:
            pass
        else:
            raise AssertionError(f"계획이 거부되지 않음: {bad}")


def wait_idle(c, timeout=15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if c.get("/api/state").json()["mode"] == "idle":
            return True
        time.sleep(0.05)
    return False


def test_cartesian_api(tmp_path):
    cfg = AppConfig(mock=True, programs_dir=tmp_path, kinematics_file=tmp_path / "kin.json",
                    max_joint_speed=360, max_gripper_speed=400, min_segment_time=0.1, approach_speed_ratio=1.0)
    app = create_app(cfg)
    with TestClient(app) as c:
        assert c.post("/api/connect", json={}).status_code == 200
        assert (tmp_path / "kin.json").exists()
        c.post("/api/move", json={"joints": COMFY, "speed": 100})
        assert wait_idle(c)
        st = c.get("/api/state").json()
        p0 = st["pose"]
        assert p0 and abs(p0["z"] - 100.4) < 1.0

        # 직교 조그 Z +10 mm → X, Y, 피치 유지
        r = c.post("/api/cart/jog", json={"axis": "z", "delta": 10, "speed": 100})
        assert r.status_code == 200, r.text
        assert wait_idle(c)
        p1 = c.get("/api/state").json()["pose"]
        assert abs(p1["z"] - p0["z"] - 10) < 1.0
        assert abs(p1["x"] - p0["x"]) < 1.0 and abs(p1["y"] - p0["y"]) < 1.0
        assert abs(p1["pitch"] - p0["pitch"]) < 1.0

        # 좌표 이동 MoveL / MoveJ
        target = {"x": 220.0, "y": 60.0, "z": 120.0, "pitch": 45.0, "roll": 10.0}
        for motion in ("MoveL", "MoveJ"):
            c.post("/api/move", json={"joints": COMFY, "speed": 100})
            assert wait_idle(c)
            r = c.post("/api/cart/move", json={"pose": target, "speed": 100, "motion": motion})
            assert r.status_code == 200, r.text
            assert wait_idle(c)
            p = c.get("/api/state").json()["pose"]
            for kk, v in target.items():
                assert abs(p[kk] - v) < 1.0, (motion, kk, p[kk], v)

        # 도달 불가 / 바닥 아래
        assert c.post("/api/cart/move", json={"pose": {"x": 700}, "speed": 50}).status_code == 400
        assert c.post("/api/cart/move", json={"pose": {"z": -30}, "speed": 50}).status_code == 400

        # MoveL 포인트 티칭 & 재생
        c.post("/api/move", json={"joints": COMFY, "speed": 100})
        assert wait_idle(c)
        c.post("/api/program/waypoints", json={"speed": 100, "motion": "MoveJ"})
        c.post("/api/cart/jog", json={"axis": "y", "delta": 50, "speed": 100})
        assert wait_idle(c)
        r = c.post("/api/program/waypoints", json={"speed": 100, "motion": "MoveL"})
        wp = r.json()["waypoint"]
        assert wp["motion"] == "MoveL" and wp["pose"] and abs(wp["pose"]["y"] - (p0["y"] + 50)) < 1.0

        # 좌표 편집 → IK 로 관절값 갱신
        r = c.patch(f"/api/program/waypoints/{wp['id']}", json={"pose": {"z": 140}})
        assert r.status_code == 200, r.text
        wp2 = [w for w in r.json()["program"]["waypoints"] if w["id"] == wp["id"]][0]
        assert abs(wp2["pose"]["z"] - 140) < 1.0 and abs(wp2["pose"]["y"] - wp["pose"]["y"]) < 1.0
        assert c.patch(f"/api/program/waypoints/{wp['id']}", json={"pose": {"x": 800}}).status_code == 400

        r = c.post("/api/play", json={"loops": 2})
        assert r.status_code == 200, r.text
        assert wait_idle(c, 30)
        p = c.get("/api/state").json()["pose"]
        assert abs(p["z"] - 140) < 1.0

        # 저장 → 불러오기 시 motion/pose 유지
        c.post("/api/programs/save", json={"name": "cart"})
        c.post("/api/programs/load", json={"name": "cart"})
        wps = c.get("/api/program").json()["program"]["waypoints"]
        assert [w["motion"] for w in wps] == ["MoveJ", "MoveL"]


if __name__ == "__main__":
    import tempfile

    test_fk_reference_poses()
    test_ik_round_trip()
    test_linear_path_is_straight()
    with tempfile.TemporaryDirectory() as d:
        test_cartesian_api(Path(d))
    print("OK")
