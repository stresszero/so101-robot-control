"""실제 SO-101 실행부: 직선 이동, 처짐 보정, 접촉을 인식하는 그리퍼."""

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # 저장소 루트. 고전 방식의 기구학을 함께 쓴다

from classic_control.app import kinematics  # noqa: E402
from classic_control.app.config import AppConfig, JOINT_NAMES  # noqa: E402
from classic_control.app.kinematics import ARM_JOINTS, KinematicsSettings, SO101Kinematics  # noqa: E402
from classic_control.app.motion.cartesian import LinearPlanner, PlanningError  # noqa: E402
from classic_control.app.motion.trajectory import QUINTIC_PEAK_RATIO, plan_joint_segment  # noqa: E402

from .reader import PositionReader  # noqa: E402

CONFIG_FILE = HERE / "config.json"
_source = CONFIG_FILE if CONFIG_FILE.exists() else HERE / "config.example.json"  # 예시 값으로는 테스트만 할 수 있다
CONFIG = json.loads(_source.read_text(encoding="utf-8"))
STOP_FILE = HERE / "STOP"
READY = {"shoulder_pan": 0.0, "shoulder_lift": -77.0, "elbow_flex": 55.0, "wrist_flex": 60.0, "wrist_roll": 0.0}
HZ = 50
LIMIT_MARGIN_DEG = 2.0
NEAR_TABLE_MM = 60.0  # 이보다 낮은 곳으로 가거나 거기서 떠날 때는 천천히, 정밀하게 움직인다
MAX_BIAS_DEG = 5.0  # 처짐 보정 상한
MAX_LAG_DEG = 15.0  # 이보다 뒤처지면 충돌로 보고 정지


# 기구학 모델은 원래 그리퍼 기준이다. 다른 그리퍼를 달았으면 길어진 만큼 손끝을 진행 방향으로 늘린다.
kinematics._TOOL = kinematics._matmul(kinematics._TOOL, [
    [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, CONFIG["tool_extension_mm"] / 1000], [0, 0, 0, 1]])


def opening(raw: float) -> float:
    """모터 값과 열림(%)을 서로 바꾼다. 닫힘이 모터 값 0인지 100인지는 그리퍼마다 다르다."""
    return 100.0 - raw if CONFIG["gripper_closed_at"] == 100 else raw


class ArmError(RuntimeError):
    """움직이지 못했거나 중간에 멈춘 이유. 모델에 그대로 전달한다."""


class StopRequested(RuntimeError):
    pass


def stop_requested() -> bool:
    if STOP_FILE.exists():
        return True
    if sys.platform == "win32" and sys.stdin and sys.stdin.isatty():
        import msvcrt

        if msvcrt.kbhit():
            msvcrt.getwch()
            return True
    elif sys.stdin and sys.stdin.isatty():
        import select

        if select.select([sys.stdin], [], [], 0)[0]:  # Linux/macOS에서는 Enter를 눌러야 전달된다
            sys.stdin.readline()
            return True
    return False


def require_config(*names: str) -> None:
    """장비마다 다른 값은 추측하지 않는다. 비어 있으면 움직이기 전에 멈춘다."""
    if not CONFIG_FILE.exists():
        raise SystemExit("agent/config.example.json을 agent/config.json으로 복사한 뒤 값을 채우세요.")
    empty = [name for name in names if CONFIG[name] is None or
             isinstance(CONFIG[name], dict) and None in CONFIG[name].values()]
    if empty:
        raise SystemExit(f"agent/config.json에서 값을 채우세요: {', '.join(empty)}")
    if "gripper_closed_at" in names and CONFIG["gripper_closed_at"] not in (0, 100):
        raise SystemExit("gripper_closed_at은 0 또는 100이어야 합니다.")


class Arm:
    def __init__(self, table_z: float | None = None, grip: str = "normal"):
        require_config("port", "gripper_closed_at")
        grip = CONFIG["grip"][grip]
        self.grip_torque = int(grip["torque"])  # 모터에 저장된 상한(Max_Torque_Limit, 지금 500)을 넘지 못한다
        self.squeeze = float(grip["squeeze"])  # 접촉 뒤 이만큼 더 닫힌 목표를 유지해 쥐는 힘을 낸다
        self.carry_speed = float(grip["speed"])  # 물체를 쥐고 움직일 때의 속도 상한
        settings = KinematicsSettings.load(HERE.parents[1] / "classic_control" / "kinematics.json")
        box = CONFIG["workspace_mm"]
        self.box = {axis: tuple(box[axis]) for axis in "xyz"}
        # 보정 전에는 책상 높이를 모르므로 probe()만 바닥 쪽으로 내려갈 수 있다.
        self.table_z = table_z
        self.floor = 25.0 if table_z is None else table_z + 3.0
        settings.z_min_mm = -40.0  # 실제 하한은 check_target()의 floor로 검사한다
        settings.max_reach_mm += CONFIG["tool_extension_mm"]
        settings.max_linear_speed_mm_s, settings.max_angular_speed_deg_s = 200.0, 100.0  # speed 비율을 곱하기 전 값
        self.kin = SO101Kinematics(settings)
        speeds = AppConfig().max_speeds()
        self.speeds = speeds
        self.planner = LinearPlanner(self.kin, speeds)
        self.reader = PositionReader(CONFIG["port"], CONFIG["robot_id"])
        self.bus = self.reader.bus
        self.goal: dict[str, float] = {}
        self.bias = dict.fromkeys(ARM_JOINTS, 0.0)
        self.holding = False
        self.max_lag = 0.0  # 마지막 이동에서 가장 크게 뒤처진 각도
        self.guard = None  # 이동 전에 경로의 관절값들을 받아 문제가 있으면 ArmError를 내는 함수
        self.stall: dict | None = None  # 뒤처져 멈췄을 때의 관절별 기록. 원인 분석용

    # ------------------------------------------------------------ 연결
    def connect(self) -> None:
        if STOP_FILE.exists():
            raise ArmError(f"정지 파일이 남아 있습니다. 확인 후 삭제하세요: {STOP_FILE}")
        self.reader.connect()
        limits = {}
        for axis in ARM_JOINTS:
            cal = self.bus.calibration[axis]
            half = (cal.range_max - cal.range_min) * 180 / 4095
            limits[axis] = (-half + LIMIT_MARGIN_DEG, half - LIMIT_MARGIN_DEG)
        self.kin.set_joint_limits(limits)
        modes = self.bus.sync_read("Operating_Mode", normalize=False, num_retry=5)
        if any(modes.values()):
            raise ArmError(f"위치 제어 모드가 아닙니다: {modes}")
        limit = int(self.bus.read("Max_Torque_Limit", "gripper", normalize=False, num_retry=5))
        self.bus.write("Torque_Limit", "gripper", min(limit, self.grip_torque), normalize=False, num_retry=5)
        # 이 모터는 Goal_Position을 쓰는 순간 토크가 켜진다. 반드시 현재 위치를 먼저 쓴다.
        seed = self.bus.sync_read("Present_Position", normalize=False, num_retry=5)
        # 이전 실행이 물체를 쥔 채 끝났다면 그리퍼 목표는 그대로 둔다. 현재 위치로 바꾸면 놓친다.
        percent = self.read()["gripper"]
        if self.bus.read("Torque_Enable", "gripper", normalize=False, num_retry=5):
            kept = float(self.bus.read("Goal_Position", "gripper", num_retry=5))
            self.holding = 2.5 < opening(percent) - opening(kept) <= 2 * max(g["squeeze"] for g in CONFIG["grip"].values())
            if self.holding:
                seed["gripper"] = self.bus.read("Goal_Position", "gripper", normalize=False, num_retry=5)
        self.bus.sync_write("Goal_Position", seed, normalize=False)
        if self.bus.sync_read("Goal_Position", normalize=False, num_retry=5) != seed:
            raise ArmError("시작 목표를 확인하지 못했습니다.")
        self.bus.enable_torque(num_retry=5)
        self.goal = self.read()
        if self.holding:
            self.goal["gripper"] = kept

    def disconnect(self, release: bool = False) -> None:
        """release=False면 토크를 유지해 팔이 떨어지지 않는다."""
        if self.bus.is_connected:
            self.bus.disconnect(disable_torque=release)

    def read(self) -> dict[str, float]:
        values = self.bus.sync_read("Present_Position", num_retry=5)
        return {axis: float(values[axis]) for axis in JOINT_NAMES}

    def pose(self) -> dict[str, float]:
        return self.kin.pose(self.read())

    def freeze(self) -> None:
        """팔은 지금 위치에서 멈춘다. 그리퍼 목표는 유지해 물체를 놓치지 않는다."""
        now = self.bus.sync_read("Present_Position", ARM_JOINTS, num_retry=5)
        self.bus.sync_write("Goal_Position", now)
        self.goal |= {axis: float(now[axis]) for axis in ARM_JOINTS}
        self.bias = dict.fromkeys(ARM_JOINTS, 0.0)

    # ------------------------------------------------------------ 이동
    def _send(self, q: dict[str, float]) -> None:
        arm = {}
        for axis in ARM_JOINTS:
            low, high = self.kin.limits[axis]
            value = q[axis] + self.bias[axis]
            # 휴식 자세는 한계 바깥일 수 있으므로 계획값 자체는 허용하고 보정만 제한한다.
            arm[axis] = min(max(value, min(low, q[axis])), max(high, q[axis]))
        self.bus.sync_write("Goal_Position", arm)

    def _run(self, segment, tolerance: float = 0.3) -> None:
        start = time.perf_counter()
        late, self.max_lag, self.stall, trace = 0, 0.0, None, []
        try:
            while True:
                if stop_requested():
                    raise StopRequested("정지 요청")
                t = time.perf_counter() - start
                q = segment.sample(min(t, segment.duration))
                self._send(q)
                now = self.read()
                error = {axis: q[axis] + self.bias[axis] - now[axis] for axis in ARM_JOINTS}
                worst = max(error, key=lambda axis: abs(error[axis]))
                lag = abs(error[worst])
                trace.append([round(t, 3)] + [round(v[axis], 1) for v in (q, now) for axis in ARM_JOINTS])
                self.max_lag = max(self.max_lag, lag)
                late = late + 1 if lag > MAX_LAG_DEG else 0
                if late >= 5:
                    self.stall = {"axis": worst, "duration": round(segment.duration, 2), "bias": dict(self.bias),
                                  "columns": "t, 계획 5관절, 실제 5관절", "trace": trace}
                    raise ArmError(f"{worst} 관절이 목표보다 {lag:.0f}° 뒤처져 멈췄습니다. 무언가에 닿았을 수 있습니다.")
                if t >= segment.duration:
                    break
                time.sleep(max(0.0, 1 / HZ - (time.perf_counter() - start - t)))
            self.goal |= {axis: q[axis] for axis in ARM_JOINTS}
            self._settle(tolerance)
        except BaseException:
            self.freeze()
            if self.stall:
                try:
                    for name in ("Present_Load", "Present_Voltage", "Present_Temperature"):
                        self.stall[name] = self.bus.sync_read(name, ARM_JOINTS, normalize=False, num_retry=5)
                except Exception as error:  # 기록 실패가 멈춘 이유를 가리지 않게 한다
                    self.stall["read_error"] = str(error)
            raise

    def _still(self, timeout: float = 1.0) -> dict[str, float]:
        """속도로 정지를 판정한다. 목표 도달 여부는 따지지 않는다."""
        previous = self.read()
        deadline = time.perf_counter() + timeout
        steady = 0
        while time.perf_counter() < deadline and steady < 3:
            if stop_requested():
                raise StopRequested("정지 요청")
            time.sleep(0.04)
            now = self.read()
            steady = steady + 1 if max(abs(now[a] - previous[a]) for a in JOINT_NAMES) < 0.12 else 0
            previous = now
        return previous

    def _settle(self, tolerance: float = 0.3) -> None:
        """중력 처짐만큼 목표를 조금씩 더해 실제 관절각을 계획값에 맞춘다."""
        for _ in range(6):
            now = self._still()
            error = {axis: self.goal[axis] - now[axis] for axis in ARM_JOINTS}
            if max(map(abs, error.values())) < tolerance:
                return
            for axis, value in error.items():
                self.bias[axis] = max(-MAX_BIAS_DEG, min(MAX_BIAS_DEG, self.bias[axis] + 0.7 * value))
            self._send(self.goal)
        self._still()

    def check_target(self, target: dict[str, float]) -> None:
        for axis, (low, high) in self.box.items():
            low = self.floor if axis == "z" else low
            # 경계에 서 있으면 계산 오차로 조금 벗어날 수 있다. 책상과 닿는 z에는 여유를 주지 않는다.
            slack = 0.0 if axis == "z" else 2.0
            if not low - slack <= target[axis] <= high + slack:
                raise ArmError(f"{axis}={target[axis]:.0f} mm는 허용 범위 {low:.0f}~{high:.0f} mm 밖입니다.")

    def move_to(self, speed: float | None = None, **target: float) -> dict[str, float]:
        """x, y, z(mm), pitch, roll(°) 중 준 값만 바꿔 직선으로 이동한다."""
        full = self.kin.pose(self.goal) | target
        self.check_target(full)
        near = full["z"] < NEAR_TABLE_MM
        speed = speed or CONFIG["speed_near_table" if near else "speed"]
        if self.holding:
            speed = min(speed, self.carry_speed)
        segment = self._plan(full, speed)
        if any(self.kin.pose(segment.sample(segment.duration * i / 20))["z"] < self.floor - 1 for i in range(1, 21)) \
                and self.kin.pose(self.goal)["z"] >= self.floor:
            raise ArmError("경로가 책상 높이보다 낮아집니다.")
        if self.guard:
            self.guard([segment.sample(segment.duration * i / 40) for i in range(41)])
        self._run(segment, 0.3 if near else 0.8)
        return self.pose()

    def _plan(self, full: dict[str, float], speed: float):
        """요청한 pitch로 갈 수 없거나 관절 한계 근처라 아주 느려지면 가까운 다른 pitch를 쓴다."""
        now, limits = self.kin.pose(self.goal), self.kin.settings
        turn = max(abs(full["pitch"] - now["pitch"]), abs(full["roll"] - now["roll"]))
        ideal = max(1.0, QUINTIC_PEAK_RATIO / speed * max(distance_mm(full, now) / limits.max_linear_speed_mm_s,
                                                          turn / limits.max_angular_speed_deg_s))
        best, first = None, None
        for change in (0, 3, 6, 9, 12, 15, 18, 21, 24):
            for sign in (1, -1) if change else (1,):
                pitch = full["pitch"] + sign * change
                if change and not 0 <= pitch <= 90:
                    continue
                try:
                    segment = self.planner.plan_to_pose(self.goal, full | {"pitch": pitch}, speed)
                except PlanningError as error:
                    first = first or error
                    continue
                cost = segment.duration + 0.05 * change
                if best is None or cost < best[0]:
                    best = (cost, segment)
            if best and best[1].duration <= 1.5 * ideal:
                break
        if best is None:
            raise ArmError(f"{first} 중간 지점을 거치거나 다른 위치를 쓰세요.")
        return best[1]

    def move_joints(self, target: dict[str, float], speed: float | None = None) -> None:
        speed = speed or CONFIG["speed"]
        start = {axis: self.goal[axis] for axis in ARM_JOINTS}
        self._run(plan_joint_segment(start, target, self.speeds, speed))

    def ready(self) -> None:
        if self.holding:
            return  # 쥐고 있는 물체를 끌고 가지 않도록 그 자리에서 이어간다
        # 낮은 자세에서 시작하면 먼저 들어 올려 물체를 쓸지 않는다.
        pose = self.kin.pose(self.goal)
        near = max(abs(self.goal[axis] - READY[axis]) for axis in ARM_JOINTS) < 4
        if self.goal["shoulder_lift"] > -90 and pose["z"] < 170 and not near:
            # 컵이나 물체를 치지 않게 먼저 올린다.
            for z, pitch in ((195.0, 30.0), (180.0, 40.0), (130.0, 45.0)):
                try:
                    self.move_to(z=max(z, pose["z"]), pitch=pitch)
                    break
                except ArmError:
                    continue
        self.move_joints(READY)

    # ------------------------------------------------------------ 그리퍼
    def gripper(self, percent: float) -> dict:
        """0=닫힘, 100=열림. 물체에 막혀 멈추는 것은 오류가 아니라 접촉이다."""
        percent = max(0.0, min(100.0, float(percent)))
        value = opening(self.read()["gripper"])
        closing = percent < value
        history = []
        try:
            while True:
                if stop_requested():
                    raise StopRequested("정지 요청")
                step = CONFIG["gripper_speed"] / HZ
                value = max(percent, value - step) if closing else min(percent, value + step)
                self.bus.sync_write("Goal_Position", {"gripper": opening(value)})
                time.sleep(1 / HZ)
                actual = opening(self.read()["gripper"])
                history = (history + [actual])[-12:]
                stalled = len(history) == 12 and max(history) - min(history) < 0.5
                if stalled and (value == percent or abs(value - actual) > self.squeeze):
                    break
        except BaseException:
            self.bus.sync_write("Goal_Position", {"gripper": self.read()["gripper"]})
            raise
        blocked = closing and actual - percent > 2.5
        hold = max(0.0, actual - self.squeeze) if blocked else percent
        self.goal["gripper"] = opening(hold)
        self.bus.sync_write("Goal_Position", {"gripper": self.goal["gripper"]})
        self.holding = blocked
        return {"opening_percent": round(actual, 1), "contact": blocked}

    def dropped(self) -> bool:
        """쥐고 있어야 할 물체가 빠졌는지. 빠지면 그리퍼가 더 닫힌 목표까지 따라 들어간다."""
        return self.holding and opening(self.read()["gripper"]) - opening(self.goal["gripper"]) <= 2.0

    def grip_load(self) -> int:
        """그리퍼 부하(최대 토크 대비 0.1%). 250을 2초 넘기면 모터가 스스로 힘을 20%로 줄여 물체를 놓칠 수 있다."""
        return abs(int(self.bus.sync_read("Present_Load", ["gripper"], normalize=False, num_retry=5)["gripper"]))

    # ------------------------------------------------------------ 책상 높이
    def _load(self) -> dict[str, float]:
        """정지 상태의 관절 부하 중앙값(최대 토크 대비 0.1% 단위)."""
        axes = ARM_JOINTS[1:4]
        rows = [self.bus.sync_read("Present_Load", axes, normalize=False, num_retry=5) for _ in range(7)]
        return {axis: sorted(row[axis] for row in rows)[3] for axis in axes}

    def probe(self, x: float, y: float, pitch: float = 60.0, start_z: float = 50.0, lowest: float = 0.0,
              trace: list | None = None) -> float:
        """천천히 내려가다 관절 부하가 바뀌는 높이를 돌려준다. 그리퍼를 닫고 쓴다.

        출력물로 만든 팔은 휘기 때문에 책상을 눌러도 관절각은 목표에 도달한다. 각도로는 접촉을 알 수 없다.
        """
        self.move_to(x=x, y=y, z=start_z, pitch=pitch, roll=0.0)
        base = self.kin.pose(self.goal)
        z, history = start_z, []
        try:
            while z > lowest:
                z -= 2.0
                q, info = self.kin.ik(base | {"z": z}, self.goal)
                if not info["converged"]:
                    raise ArmError("책상을 찾기 전에 도달 한계에 걸렸습니다.")
                self.goal |= {axis: q[axis] for axis in ARM_JOINTS}
                self._send(self.goal)
                self._settle()
                load, actual = self._load(), self.pose()["z"]
                if trace is not None:
                    trace.append((round(actual, 1), list(load.values())))
                if len(history) >= 4:
                    free = {axis: sorted(h[axis] for h in history)[len(history) // 2] for axis in load}
                    if sum(abs(load[axis] - free[axis]) for axis in load) > 80:
                        return actual
                history.append(load)
            raise ArmError(f"{lowest:.0f} mm까지 내려갔지만 책상에 닿지 않았습니다.")
        finally:
            self.freeze()
            floor, self.floor = self.floor, -40.0
            try:
                self.move_to(z=start_z + 30)
            finally:
                self.floor = floor


def distance_mm(a: dict, b: dict) -> float:
    return math.dist([a[k] for k in "xyz"], [b[k] for k in "xyz"])
