"""직교 공간 직선 이동(MoveL) 계획.

툴 끝 위치를 직선으로, 피치·롤(wrist_roll)·그리퍼를 선형으로 보간하면서 경로 전체를 미리 IK 로 풀어
관절 경로 표를 만든다. 실행 중에는 IK 를 풀지 않고 표를 보간만 하므로 제어 주기가 일정하다.

미리 검사하는 것:
- 모든 경로점에서 IK 수렴 (작업 공간 밖이면 거부)
- 최저 높이(z_min), 최대 도달 거리
- 인접 경로점 사이 관절 변화량 (특이점 근처의 급격한 관절 회전 거부)
- 경로 끝 IK 해와 티칭 관절값의 일치 (다른 자세 해로 끝나는 경우 거부)

이동 시간은 직선 속도·각속도 한계와, 경로 위 관절 속도 한계를 모두 만족하도록 정한다.
(특이점 근처처럼 관절이 빨리 돌아야 하는 구간이 있으면 자동으로 느려진다.)
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

from ..config import JOINT_NAMES
from ..kinematics import SO101Kinematics
from .trajectory import QUINTIC_PEAK_RATIO, quintic


class PlanningError(RuntimeError):
    """사용자에게 보여줄 경로 계획 실패 사유."""


@dataclass
class JointPathSegment:
    """미리 계산한 관절 경로를 5차 시간 스케일로 따라가는 세그먼트 (Segment 프로토콜)."""

    names: list[str]
    path: list[list[float]]  # (N, len(names)), 경로 매개변수 s 를 균등 분할
    duration: float

    @property
    def start(self) -> dict[str, float]:
        return dict(zip(self.names, self.path[0]))

    @property
    def end(self) -> dict[str, float]:
        return dict(zip(self.names, self.path[-1]))

    def sample(self, t: float) -> dict[str, float]:
        s = 1.0 if self.duration <= 0 else quintic(t / self.duration)
        n = len(self.path)
        x = s * (n - 1)
        i = min(int(x), n - 2)
        f = x - i
        a, b = self.path[i], self.path[i + 1]
        return {name: a[k] + (b[k] - a[k]) * f for k, name in enumerate(self.names)}


def _key(d: dict[str, float]) -> tuple:
    return tuple(round(float(d[k]), 3) for k in sorted(d))


class LinearPlanner:
    def __init__(
        self,
        kin: SO101Kinematics,
        max_joint_speeds: dict[str, float],
        min_duration: float = 0.3,
        cache_size: int = 256,
    ) -> None:
        self.kin = kin
        self.max_joint_speeds = max_joint_speeds
        self.min_duration = min_duration
        self._cache: OrderedDict[tuple, list[list[float]]] = OrderedDict()
        self._cache_size = cache_size

    # -------------------------------------------------------------- 경로
    def _path(self, q0: dict[str, float], target: dict[str, float], gripper_end: float,
              snap: dict[str, float] | None) -> list[list[float]]:
        key = (_key(q0), _key(target), round(gripper_end, 3), _key(snap) if snap else None)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        kin = self.kin
        st = kin.settings
        p0 = kin.pose(q0)
        dx, dy, dz = target["x"] - p0["x"], target["y"] - p0["y"], target["z"] - p0["z"]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        dpitch = (target["pitch"] - p0["pitch"] + 180.0) % 360.0 - 180.0
        droll = target["roll"] - p0["roll"]
        n = int(max(math.ceil(dist / st.path_step_mm), math.ceil(abs(dpitch) / st.path_step_deg),
                    math.ceil(abs(droll) / (st.path_step_deg * 2)), 4))
        n = min(n, 600)
        g0 = float(q0.get("gripper", 0.0))

        problem = kin.check_workspace(target)
        if problem:
            raise PlanningError(problem)

        path: list[list[float]] = [[float(q0[j]) for j in JOINT_NAMES]]
        seed = dict(q0)
        for i in range(1, n + 1):
            s = i / n
            tp = {
                "x": p0["x"] + dx * s,
                "y": p0["y"] + dy * s,
                "z": p0["z"] + dz * s,
                "pitch": p0["pitch"] + dpitch * s,
                "roll": p0["roll"] + droll * s,
            }
            problem = kin.check_workspace(tp)
            if problem:
                raise PlanningError(f"직선 경로가 작업 영역을 벗어납니다: {problem}")
            q, info = kin.ik(tp, seed)
            if not info["converged"]:
                raise PlanningError(
                    f"직선 경로 {s * 100:.0f}% 지점에 도달할 수 없습니다 "
                    f"(오차 {info['pos_err_mm']:.1f} mm / {info['pitch_err_deg']:.1f}°). "
                    "작업 공간 밖이거나 관절 한계에 걸립니다."
                )
            jump = max(abs(q[j] - seed[j]) for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"))
            if jump > st.max_joint_jump_deg:
                raise PlanningError(
                    f"직선 경로 {s * 100:.0f}% 지점에서 관절이 급격히 회전해야 합니다 ({jump:.0f}°). "
                    "특이점 근처입니다. MoveJ 를 쓰거나 중간 포인트를 추가하세요."
                )
            q["gripper"] = g0 + (gripper_end - g0) * s
            path.append([float(q[j]) for j in JOINT_NAMES])
            seed = q

        if snap is not None:
            # 경로 끝 IK 해를 티칭 관절값에 정확히 맞춘다 (작은 차이를 경로 전체에 분산)
            end = path[-1]
            diff = [float(snap[j]) - end[k] for k, j in enumerate(JOINT_NAMES)]
            arm_diff = max(abs(diff[k]) for k, j in enumerate(JOINT_NAMES) if j != "gripper")
            if arm_diff > st.end_mismatch_deg:
                raise PlanningError(
                    f"직선 경로의 끝 자세가 티칭 관절값과 {arm_diff:.1f}° 다릅니다 (다른 자세 해). "
                    "이 포인트는 MoveJ 로 이동하세요."
                )
            for i, row in enumerate(path):
                s = i / n
                for k in range(len(row)):
                    row[k] += diff[k] * s

        self._cache[key] = path
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return path

    def _duration(self, path: list[list[float]], q0: dict[str, float], target: dict[str, float],
                  gripper_end: float, speed_ratio: float) -> float:
        st = self.kin.settings
        ratio = min(1.0, max(0.01, speed_ratio))
        p0 = self.kin.pose(q0)
        dist = math.dist((p0["x"], p0["y"], p0["z"]), (target["x"], target["y"], target["z"]))
        dpitch = abs((target["pitch"] - p0["pitch"] + 180.0) % 360.0 - 180.0)
        droll = abs(target["roll"] - p0["roll"])
        dgrip = abs(gripper_end - float(q0.get("gripper", 0.0)))
        t_cart = QUINTIC_PEAK_RATIO * max(
            dist / (st.max_linear_speed_mm_s * ratio),
            max(dpitch, droll) / (st.max_angular_speed_deg_s * ratio),
            dgrip / (self.max_joint_speeds.get("gripper", 100.0) * ratio),
        )
        # 경로 위 관절 속도: |dq/ds| 최대값 × (피크 ds/dt = 1.875 / T) ≤ 관절 최대 속도
        n = len(path) - 1
        t_joint = 0.0
        for k, j in enumerate(JOINT_NAMES):
            dqds = max(abs(path[i + 1][k] - path[i][k]) for i in range(n)) * n
            t_joint = max(t_joint, QUINTIC_PEAK_RATIO * dqds / (self.max_joint_speeds[j] * ratio))
        return max(t_cart, t_joint, self.min_duration)

    # -------------------------------------------------------------- 공개 API
    def plan_to_joints(self, q0: dict[str, float], q1: dict[str, float], speed_ratio: float) -> JointPathSegment:
        """두 관절 자세 사이를 툴 끝 직선으로 잇는 경로 (티칭 포인트 MoveL)."""
        target = self.kin.pose(q1)
        g1 = float(q1.get("gripper", q0.get("gripper", 0.0)))
        path = self._path(q0, target, g1, q1)
        return JointPathSegment(list(JOINT_NAMES), path, self._duration(path, q0, target, g1, speed_ratio))

    def plan_to_pose(self, q0: dict[str, float], target_pose: dict[str, float], speed_ratio: float,
                     gripper_end: float | None = None) -> JointPathSegment:
        """현재 관절 자세에서 직교 목표 자세까지 직선 경로 (직교 조그, 좌표 이동)."""
        p0 = self.kin.pose(q0)
        target = {k: float(target_pose.get(k, p0[k])) for k in ("x", "y", "z", "pitch", "roll")}
        g1 = float(q0.get("gripper", 0.0)) if gripper_end is None else float(gripper_end)
        path = self._path(q0, target, g1, None)
        return JointPathSegment(list(JOINT_NAMES), path, self._duration(path, q0, target, g1, speed_ratio))

    def validate(self, q0: dict[str, float], q1: dict[str, float]) -> None:
        """MoveL 가능 여부만 확인 (실패 시 PlanningError)."""
        self._path(q0, self.kin.pose(q1), float(q1.get("gripper", 0.0)), q1)
