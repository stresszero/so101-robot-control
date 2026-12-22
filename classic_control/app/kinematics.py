"""SO-101 순기구학(FK) / 역기구학(IK).

모델: TheRobotStudio `so101_new_calib.urdf` 의 관절 원점·축.
입력 관절 값은 lerobot 의 도(deg) 단위이며, 설정 파일의 관절별 부호/오프셋으로 모델 각도로 바꾼다.
    q_model[deg] = sign × q_lerobot[deg] + offset

작업 공간 표현 (5축 로봇이므로 6자유도 자세를 모두 지정할 수 없음):
    x, y, z  [mm]  : 툴 끝(gripper_frame_link) 위치, 베이스(base_link) 좌표계
    pitch    [deg] : 툴 진행 방향(approach)의 기울기. 0 = 수평 전방, +90 = 수직 아래
    roll     [deg] : 손목 회전 관절(wrist_roll) 값 그대로
    yaw      [deg] : 팔 평면의 방향 (참고용, 위치로부터 결정됨)

IK 는 shoulder_pan, shoulder_lift, elbow_flex, wrist_flex 4축으로 (x, y, z, pitch) 4개 값을 맞추는
감쇠 최소제곱(DLS) 수치 해법이며, wrist_roll 은 목표 roll 값으로 고정한다.

구현 메모: 4x4 크기의 작은 행렬만 다루므로 numpy/BLAS 없이 순수 파이썬으로 계산한다.
(작은 행렬에서는 이 편이 더 빠르고, BLAS 라이브러리 상태와 무관하게 동작한다.)
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IK_JOINTS = ARM_JOINTS[:4]
POSE_KEYS = ["x", "y", "z", "pitch", "roll"]

Mat = list[list[float]]


# ---------------------------------------------------------------- 작은 선형대수
def _matmul(A: Mat, B: Mat) -> Mat:
    n, m, p = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)] for i in range(n)]


def _post_rot_z(T: Mat, th: float) -> Mat:
    """T @ Rz(th) (4x4)."""
    c, s = math.cos(th), math.sin(th)
    out = []
    for r in T:
        out.append([c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2], r[3]])
    return out


def _solve(A: Mat, b: list[float]) -> list[float]:
    """가우스 소거 (부분 피벗)로 A x = b 풀기."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-15:
            raise ZeroDivisionError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, n):
            f = M[r][col] / M[col][col]
            if f:
                for k in range(col, n + 1):
                    M[r][k] -= f * M[col][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][k] * x[k] for k in range(i + 1, n))) / M[i][i]
    return x


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, 0, s], [0, 1, 0], [-s, 0, c]]


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def _urdf_origin(xyz, rpy) -> Mat:
    roll, pitch, yaw = rpy
    R = _matmul(_matmul(_rot_z(yaw), _rot_y(pitch)), _rot_x(roll))
    return [R[0] + [xyz[0]], R[1] + [xyz[1]], R[2] + [xyz[2]], [0.0, 0.0, 0.0, 1.0]]


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# so101_new_calib.urdf (관절 origin xyz [m], rpy [rad], 모델 한계 [deg])
_MODEL = [
    ("shoulder_pan", (0.0388353, 0.0, 0.0624), (math.pi, 0.0, -math.pi), (-110.0, 110.0)),
    ("shoulder_lift", (-0.0303992, -0.0182778, -0.0542), (-math.pi / 2, -math.pi / 2, 0.0), (-100.0, 100.0)),
    ("elbow_flex", (-0.11257, -0.028, 0.0), (0.0, 0.0, math.pi / 2), (-96.8, 96.8)),
    ("wrist_flex", (-0.1349, 0.0052, 0.0), (0.0, 0.0, -math.pi / 2), (-95.0, 95.0)),
    ("wrist_roll", (0.0, -0.0611, 0.0181), (math.pi / 2, 0.0486795, math.pi), (-157.2, 162.8)),
]
_TOOL = _urdf_origin((-0.0079, -0.000218121, -0.0981274), (0.0, math.pi, 0.0))


# ---------------------------------------------------------------- 설정
@dataclass
class IKSettings:
    damping: float = 0.02
    pos_tol_mm: float = 0.5
    pitch_tol_deg: float = 0.3
    pitch_weight_m_per_rad: float = 0.1  # 피치 오차 1 rad 를 위치 오차 몇 m 로 볼지
    max_iterations: int = 150
    max_step_deg: float = 5.0


@dataclass
class KinematicsSettings:
    # lerobot 관절값 → 모델 각도 보정 (조립/캘리브레이션 차이를 맞출 때 사용)
    joint_signs: dict[str, float] = field(default_factory=lambda: {j: 1.0 for j in ARM_JOINTS})
    joint_offsets_deg: dict[str, float] = field(default_factory=lambda: {j: 0.0 for j in ARM_JOINTS})
    # 직교 모션 안전 제한
    z_min_mm: float = 0.0  # 툴 끝이 이 높이 아래로 내려가는 직교 명령은 거부
    max_reach_mm: float = 420.0
    # 직교 속도 (속도 100 % 기준)
    max_linear_speed_mm_s: float = 120.0
    max_angular_speed_deg_s: float = 60.0
    # 직선 경로 샘플 간격
    path_step_mm: float = 2.0
    path_step_deg: float = 2.0
    max_joint_jump_deg: float = 10.0  # 샘플 사이 관절 변화가 이보다 크면 특이점으로 보고 거부
    end_mismatch_deg: float = 3.0  # 경로 끝 IK 해와 티칭 관절값 차이 허용치
    ik: IKSettings = field(default_factory=IKSettings)

    @classmethod
    def load(cls, path: Path) -> KinematicsSettings:
        s = cls()
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                ik = data.pop("ik", {})
                for k, v in data.items():
                    if k.startswith("_") or not hasattr(s, k):
                        continue
                    cur = getattr(s, k)
                    setattr(s, k, {**cur, **v} if isinstance(cur, dict) else type(cur)(v))
                for k, v in ik.items():
                    if hasattr(s.ik, k):
                        setattr(s.ik, k, type(getattr(s.ik, k))(v))
            except Exception as e:  # noqa: BLE001
                logger.error("기구학 설정 파일을 읽지 못해 기본값을 사용합니다: %s (%s)", path, e)
        else:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                data = {
                    "_설명": "q_model = sign * q_lerobot + offset (deg). 길이 mm, 각도 deg. 수정 후 서버 재시작.",
                    **asdict(s),
                }
                path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass
        return s


# ---------------------------------------------------------------- 기구학 모델
class SO101Kinematics:
    def __init__(self, settings: KinematicsSettings | None = None) -> None:
        self.settings = settings or KinematicsSettings()
        self._origins = [_urdf_origin(xyz, rpy) for _, xyz, rpy, _ in _MODEL]
        self._sign = [float(self.settings.joint_signs.get(j, 1.0)) or 1.0 for j in ARM_JOINTS]
        self._offset = [math.radians(float(self.settings.joint_offsets_deg.get(j, 0.0))) for j in ARM_JOINTS]
        # IK 관절 한계 (lerobot deg). 기본은 모델 한계, 연결 후 캘리브레이션 한계와 교집합.
        self.model_limits: dict[str, tuple[float, float]] = {}
        for name, _, _, (lo, hi) in _MODEL:
            self.model_limits[name] = self._model_to_lerobot_range(name, lo, hi)
        self.limits = dict(self.model_limits)
        # 팔 평면의 '전방' 방향 부호: q=0 에서 툴 진행 방향과 같은 쪽
        self._fwd_sign = 1.0
        T, n = self._fk_model([0.0] * 5)
        f = _cross(n, [0.0, 0.0, 1.0])
        if _dot(f, [T[0][2], T[1][2], T[2][2]]) < 0:
            self._fwd_sign = -1.0

    # -------------------------------------------------- 단위 변환
    def _model_to_lerobot_range(self, name, lo, hi):
        i = ARM_JOINTS.index(name)
        s = self._sign[i]
        off = math.degrees(self._offset[i])
        a, b = (lo - off) / s, (hi - off) / s
        return (min(a, b), max(a, b))

    def set_joint_limits(self, limits: dict[str, tuple[float, float]] | None) -> None:
        """실제 로봇(캘리브레이션 + 여유) 한계를 IK 에 반영. None 이면 URDF 모델 한계로 되돌린다.

        실제 로봇이 움직일 수 있는 범위는 캘리브레이션 범위이므로 모델 한계보다 이것을 우선한다.
        """
        for name in ARM_JOINTS:
            if limits and name in limits and limits[name][0] < limits[name][1]:
                self.limits[name] = (float(limits[name][0]), float(limits[name][1]))
            else:
                self.limits[name] = self.model_limits[name]

    def _to_model(self, joints: dict[str, float]) -> list[float]:
        return [
            self._sign[i] * math.radians(float(joints.get(j, 0.0))) + self._offset[i]
            for i, j in enumerate(ARM_JOINTS)
        ]

    def _from_model(self, q: list[float]) -> dict[str, float]:
        return {j: math.degrees((q[i] - self._offset[i]) / self._sign[i]) for i, j in enumerate(ARM_JOINTS)}

    # -------------------------------------------------- 순기구학
    def _fk_model(self, q: list[float]) -> tuple[Mat, list[float]]:
        """모델 각도(rad) → (툴 4x4, 숄더 리프트 축 방향(월드))."""
        T = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        lift_axis = [0.0, 0.0, 1.0]
        for i, (O, th) in enumerate(zip(self._origins, q)):
            T = _post_rot_z(_matmul(T, O), th)
            if i == 1:
                lift_axis = [T[0][2], T[1][2], T[2][2]]
        return _matmul(T, _TOOL), lift_axis

    def _task(self, q: list[float]) -> tuple[list[float], float]:
        """모델 각도 → ([x, y, z (m), pitch (rad)], yaw (rad))."""
        T, n = self._fk_model(q)
        a = [T[0][2], T[1][2], T[2][2]]  # 툴 진행 방향
        f = _cross(n, [0.0, 0.0, 1.0])
        nf = math.sqrt(_dot(f, f))
        f = [self._fwd_sign * v / nf for v in f] if nf > 1e-9 else [1.0, 0.0, 0.0]
        pitch = math.atan2(-a[2], _dot(a, f))
        yaw = math.atan2(f[1], f[0])
        return [T[0][3], T[1][3], T[2][3], pitch], yaw

    def fk_matrix(self, joints: dict[str, float]) -> Mat:
        return self._fk_model(self._to_model(joints))[0]

    def pose(self, joints: dict[str, float]) -> dict[str, float]:
        """관절 값(lerobot deg) → 작업 공간 자세 dict (mm, deg)."""
        task, yaw = self._task(self._to_model(joints))
        return {
            "x": task[0] * 1000.0,
            "y": task[1] * 1000.0,
            "z": task[2] * 1000.0,
            "pitch": math.degrees(task[3]),
            "roll": float(joints.get("wrist_roll", 0.0)),
            "yaw": math.degrees(yaw),
        }

    # -------------------------------------------------- 역기구학
    def ik(self, target: dict[str, float], seed: dict[str, float]) -> tuple[dict[str, float], dict]:
        """작업 공간 목표(x,y,z mm / pitch, roll deg) → 관절 값(lerobot deg).

        seed 는 초기값(보통 현재 관절값). 지정하지 않은 목표 항목은 seed 자세의 값을 유지한다.
        반환 joints 에는 seed 의 그리퍼 값이 그대로 들어간다.
        info = {converged, iterations, pos_err_mm, pitch_err_deg}
        """
        cfg = self.settings.ik
        seed_full = dict(seed)
        if "roll" in target:
            seed_full["wrist_roll"] = float(target["roll"])
        cur = self.pose(seed_full)
        tgt = {k: float(target.get(k, cur[k])) for k in POSE_KEYS}
        goal = [tgt["x"] / 1000.0, tgt["y"] / 1000.0, tgt["z"] / 1000.0, math.radians(tgt["pitch"])]
        w = cfg.pitch_weight_m_per_rad

        q = self._to_model(seed_full)
        lo, hi = [0.0] * 4, [0.0] * 4
        for i, j in enumerate(IK_JOINTS):
            a, b = self.limits[j]
            ma = self._sign[i] * math.radians(a) + self._offset[i]
            mb = self._sign[i] * math.radians(b) + self._offset[i]
            lo[i], hi[i] = min(ma, mb), max(ma, mb)
            q[i] = min(hi[i], max(lo[i], q[i]))
        max_step = math.radians(cfg.max_step_deg)
        lam2 = cfg.damping**2
        eps = 1e-6

        def err_vec(qq):
            t, _ = self._task(qq)
            e = [goal[k] - t[k] for k in range(4)]
            e[3] = _wrap(e[3])
            return e, t

        e, t = err_vec(q)
        it = 0
        for it in range(1, cfg.max_iterations + 1):
            pos_err = math.sqrt(e[0] ** 2 + e[1] ** 2 + e[2] ** 2)
            if pos_err * 1000 <= cfg.pos_tol_mm and abs(math.degrees(e[3])) <= cfg.pitch_tol_deg:
                break
            # 가중 수치 Jacobian (4x4)
            J = [[0.0] * 4 for _ in range(4)]
            for k in range(4):
                qp = q[:]
                qp[k] += eps
                tp, _ = self._task(qp)
                for r in range(3):
                    J[r][k] = (tp[r] - t[r]) / eps
                J[3][k] = w * _wrap(tp[3] - t[3]) / eps
            ew = [e[0], e[1], e[2], w * e[3]]
            # dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e
            A = [[sum(J[r][k] * J[c][k] for k in range(4)) + (lam2 if r == c else 0.0) for c in range(4)]
                 for r in range(4)]
            try:
                y = _solve(A, ew)
            except ZeroDivisionError:
                break
            dq = [sum(J[r][k] * y[r] for r in range(4)) for k in range(4)]
            m = max(abs(v) for v in dq)
            if m > max_step:
                dq = [v * max_step / m for v in dq]
            for k in range(4):
                q[k] = min(hi[k], max(lo[k], q[k] + dq[k]))
            e, t = err_vec(q)
        pos_err_mm = math.sqrt(e[0] ** 2 + e[1] ** 2 + e[2] ** 2) * 1000
        pitch_err = abs(math.degrees(e[3]))
        converged = pos_err_mm <= cfg.pos_tol_mm * 2 and pitch_err <= cfg.pitch_tol_deg * 2
        joints = self._from_model(q)
        joints["wrist_roll"] = float(seed_full.get("wrist_roll", joints["wrist_roll"]))
        if "gripper" in seed:
            joints["gripper"] = float(seed["gripper"])
        return joints, {
            "converged": converged,
            "iterations": it,
            "pos_err_mm": round(pos_err_mm, 3),
            "pitch_err_deg": round(pitch_err, 3),
        }

    def check_workspace(self, pose: dict[str, float]) -> str | None:
        """직교 목표의 간단한 안전 검사. 문제가 있으면 사유 문자열."""
        s = self.settings
        if pose["z"] < s.z_min_mm - 1e-6:
            return f"Z={pose['z']:.1f} mm 가 최저 높이 {s.z_min_mm:.0f} mm 보다 낮습니다."
        r = math.sqrt(pose["x"] ** 2 + pose["y"] ** 2 + pose["z"] ** 2)
        if r > s.max_reach_mm:
            return f"베이스로부터 거리 {r:.0f} mm 가 최대 도달 거리 {s.max_reach_mm:.0f} mm 를 넘습니다."
        return None
