"""로봇 제어기: 단일 제어 스레드가 직렬 버스를 전담한다.

- 웹 요청은 명령 큐로 넘어와 제어 스레드에서 실행된다 (버스 동시 접근 없음).
- 매 주기: 명령 처리 → 관절 값 읽기 → 모션(재생/이동/조그) 한 스텝 → 상태 스냅샷 갱신.
- 토크를 켤 때는 드라이버가 목표값을 현재값으로 맞춘 뒤 켠다 (튀는 동작 방지).
- 모션 명령(재생/이동/조그)은 필요한 관절의 토크를 자동으로 켠다.
- 모션 중 관련 관절의 토크를 끄면 모션이 즉시 중단된다.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from .config import JOINT_LABELS, JOINT_NAMES, JOINT_UNITS, AppConfig
from .kinematics import ARM_JOINTS, POSE_KEYS, SO101Kinematics
from .motion import LinearPlanner, PlanningError, Segment, plan_joint_segment
from .program import Program
from .robot import MockDriver, RobotDriver, SO101Driver

logger = logging.getLogger(__name__)


class ControllerError(RuntimeError):
    """사용자에게 그대로 보여줄 수 있는 오류."""


@dataclass
class MotionStep:
    target: dict[str, float]
    speed_ratio: float
    dwell: float = 0.0
    index: int | None = None
    label: str = ""
    motion: str = "MoveJ"  # "MoveJ" (관절 보간) | "MoveL" (툴 끝 직선)
    segment: Segment | None = None  # 미리 계획된 세그먼트 (직교 조그/좌표 이동)


@dataclass
class _Motion:
    kind: str  # "play" | "move" | "jog" | "cjog"
    steps: Iterator[MotionStep]
    joints: set[str]
    setpoint: dict[str, float]
    step_mode: bool = False
    paused: bool = False
    current: MotionStep | None = None
    segment: Segment | None = None
    phase: float = 0.0
    dwell_left: float = 0.0
    loop: int = 1
    loops: int = 1
    total: int = 0
    program_name: str = ""
    extra: dict = field(default_factory=dict)


def default_calibration_file(robot_id: str, calibration_dir: Path | None) -> Path | None:
    if calibration_dir:
        return Path(calibration_dir) / f"{robot_id}.json"
    try:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

        return HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / f"{robot_id}.json"
    except Exception:  # noqa: BLE001
        return None


class RobotController:
    def __init__(self, cfg: AppConfig, kin: SO101Kinematics | None = None) -> None:
        self.cfg = cfg
        self.kin = kin
        self.planner = LinearPlanner(kin, cfg.max_speeds(), cfg.min_segment_time) if kin else None
        self.port = cfg.port
        self.robot_id = cfg.robot_id
        self.driver: RobotDriver | None = None

        self._cmds: Queue[tuple[Callable[[], Any], Future]] = Queue()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()

        self._positions: dict[str, float] = {}
        self._positions_sampled_ms: float | None = None
        self._torque: dict[str, bool] = {}
        self._limits: dict[str, tuple[float, float]] = {}
        self._motion: _Motion | None = None
        self._override = 1.0
        self._comm_errors = 0
        self._last_error = ""
        self._loop_hz = 0.0
        self._last_torque_poll = 0.0

        self._kin_info = None
        if kin is not None:
            st = kin.settings
            self._kin_info = {
                "z_min_mm": st.z_min_mm,
                "max_reach_mm": st.max_reach_mm,
                "max_linear_speed_mm_s": st.max_linear_speed_mm_s,
                "offsets": dict(st.joint_offsets_deg),
                "signs": dict(st.joint_signs),
            }

        self._events: deque[dict] = deque(maxlen=200)
        self._event_id = 0
        self._state: dict = {}
        self._publish()

    # ================================================================ 수명 주기
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name="robot-control", daemon=True)
        self._thread.start()
        if self.cfg.auto_connect:
            try:
                self.connect()
            except Exception as e:  # noqa: BLE001
                self.log(f"자동 연결 실패: {e}", "error")

    def shutdown(self) -> None:
        try:
            if self.driver is not None:
                self.disconnect()
        except Exception as e:  # noqa: BLE001
            logger.warning("종료 중 연결 해제 실패: %s", e)
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=3)

    # ================================================================ 이벤트 로그
    def log(self, msg: str, level: str = "info") -> None:
        getattr(logger, "error" if level == "error" else "warning" if level == "warn" else "info")(msg)
        with self._state_lock:
            self._event_id += 1
            self._events.append({"id": self._event_id, "t": time.strftime("%H:%M:%S"), "level": level, "msg": msg})

    # ================================================================ 명령 전달
    def _submit(self, fn: Callable[[], Any], timeout: float = 15.0) -> Any:
        if threading.current_thread() is self._thread:
            return fn()
        fut: Future = Future()
        self._cmds.put((fn, fut))
        return fut.result(timeout=timeout)

    def _drain_commands(self) -> None:
        while True:
            try:
                fn, fut = self._cmds.get_nowait()
            except Empty:
                return
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn())
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)

    # ================================================================ 제어 루프
    def _run(self) -> None:
        period = 1.0 / self.cfg.control_hz
        last = time.perf_counter()
        next_t = last
        hz_window: deque[float] = deque(maxlen=50)
        while not self._stop_evt.is_set():
            now = time.perf_counter()
            dt = min(now - last, 0.1)
            if now > last:
                hz_window.append(now - last)
            last = now

            self._drain_commands()

            if self.driver is not None and self.driver.is_connected:
                self._read_state()
                if self._motion is not None:
                    try:
                        self._step_motion(dt)
                    except Exception as e:  # noqa: BLE001
                        self._motion = None
                        self.log(f"모션 중 오류로 정지: {e}", "error")

            if hz_window:
                self._loop_hz = len(hz_window) / max(1e-6, sum(hz_window))
            self._publish()

            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()

    def _read_state(self) -> None:
        try:
            pos = self.driver.read_positions()
            with self._state_lock:
                self._positions = pos
                self._positions_sampled_ms = time.time_ns() / 1_000_000
            if self._comm_errors > self.cfg.max_consecutive_errors:
                self.log("통신이 복구되었습니다.")
            self._comm_errors = 0
        except Exception as e:  # noqa: BLE001
            self._comm_errors += 1
            self._last_error = str(e)
            if self._comm_errors == 1:
                self.log(f"관절 값 읽기 실패: {e}", "warn")
            if self._comm_errors == self.cfg.max_consecutive_errors + 1:
                if self._motion is not None:
                    self._motion = None
                    self.log("통신 오류가 계속되어 모션을 중단했습니다.", "error")
                self.log("통신 오류 상태입니다. 케이블/전원을 확인하세요.", "error")
            return

        # 토크 상태 주기적 확인 (모터 보호 기능으로 꺼졌을 수도 있음), 모션 중에는 생략
        now = time.monotonic()
        if self._motion is None and now - self._last_torque_poll > 1.0:
            self._last_torque_poll = now
            try:
                torque = self.driver.read_torque()
                with self._state_lock:
                    self._torque = torque
            except Exception:  # noqa: BLE001
                pass

    # ================================================================ 모션 실행
    def _soft_limit(self, k: str) -> tuple[float, float]:
        lo, hi = self._limits.get(k, (-1e9, 1e9))
        m = self.cfg.limit_margin_deg
        if JOINT_UNITS.get(k) == "deg" and hi - lo > 2 * m:
            lo, hi = lo + m, hi - m
        return lo, hi

    def _soft_limits(self) -> dict[str, tuple[float, float]]:
        return {k: self._soft_limit(k) for k in self._limits}

    def _clamp(self, joints: dict[str, float]) -> dict[str, float]:
        out = {}
        for k, v in joints.items():
            lo, hi = self._soft_limit(k)
            out[k] = min(hi, max(lo, float(v)))
        return out

    def _step_motion(self, dt: float) -> None:
        m = self._motion
        if m.paused:
            return

        if m.segment is None and m.dwell_left <= 0:
            step = next(m.steps, None)
            if step is None:
                self._finish_motion()
                return
            m.current = step
            if step.segment is not None:
                m.segment = step.segment
            elif step.motion == "MoveL":
                start = {k: m.setpoint.get(k, self._positions[k]) for k in JOINT_NAMES}
                target = self._clamp({**start, **step.target})
                try:
                    m.segment = self._planner().plan_to_joints(start, target, step.speed_ratio)
                except PlanningError as e:
                    self._motion = None
                    self.log(f"{step.label or '목표'}(MoveL) 경로 계획 실패로 정지: {e}", "error")
                    return
            else:
                start = {k: m.setpoint.get(k, self._positions[k]) for k in step.target}
                m.segment = plan_joint_segment(
                    start, self._clamp(step.target), self.cfg.max_speeds(), step.speed_ratio,
                    self.cfg.min_segment_time,
                )
            m.phase = 0.0

        if m.segment is not None:
            m.phase = min(m.segment.duration, m.phase + dt * self._override)
            sp = {k: v for k, v in m.segment.sample(m.phase).items() if k in m.joints}
            self.driver.write_goals(sp)
            m.setpoint.update(sp)
            if m.phase >= m.segment.duration:
                m.segment = None
                m.dwell_left = m.current.dwell if m.current else 0.0
                if m.step_mode and m.kind == "play":
                    m.paused = True
                    self.log(f"스텝 완료: {m.current.label} — '재개'를 누르면 다음 포인트로 이동합니다.")
        elif m.dwell_left > 0:
            m.dwell_left -= dt

    def _finish_motion(self) -> None:
        m = self._motion
        self._motion = None
        if m.kind == "play":
            self.log(f"재생 완료: {m.program_name}")
        elif m.kind == "move" and m.extra.get("label"):
            self.log(f"이동 완료: {m.extra['label']}")

    def _planner(self) -> LinearPlanner:
        if self.planner is None:
            raise ControllerError("기구학 모듈이 비활성화되어 있습니다.")
        return self.planner

    def _ensure_connected(self) -> None:
        if self.driver is None or not self.driver.is_connected:
            raise ControllerError("로봇이 연결되어 있지 않습니다.")
        if self._comm_errors > self.cfg.max_consecutive_errors:
            raise ControllerError("통신 오류 상태입니다. 연결을 확인하세요.")
        if not self._positions:
            raise ControllerError("관절 값을 아직 읽지 못했습니다.")

    def _ensure_torque(self, joints: Iterable[str]) -> None:
        off = [j for j in joints if not self._torque.get(j, False)]
        if off:
            self.driver.set_torque(off, True)
            with self._state_lock:
                for j in off:
                    self._torque[j] = True
            self.log(f"모션을 위해 토크를 켰습니다: {', '.join(off)}")

    def _start_motion(self, motion: _Motion) -> None:
        self._ensure_torque(motion.joints)
        self._motion = motion

    # ================================================================ 공개 API
    def connect(self, port: str | None = None, robot_id: str | None = None) -> None:
        def _do():
            if self.driver is not None and self.driver.is_connected:
                raise ControllerError("이미 연결되어 있습니다.")
            if port:
                self.port = port
            if robot_id:
                self.robot_id = robot_id
            if self.cfg.mock:
                drv: RobotDriver = MockDriver(default_calibration_file(self.robot_id, self.cfg.calibration_dir))
            else:
                drv = SO101Driver(
                    self.port,
                    self.robot_id,
                    self.cfg.calibration_dir,
                    self.cfg.disable_torque_on_disconnect,
                )
            drv.connect()
            self.driver = drv
            self._limits = drv.joint_limits()
            if self.kin is not None:
                # IK 는 실제로 보낼 수 있는 범위(캘리브레이션 범위 - 여유) 안에서만 해를 찾는다
                self.kin.set_joint_limits(self._soft_limits())
                self.planner._cache.clear()
            self._comm_errors = 0
            self._motion = None
            with self._state_lock:
                self._torque = drv.read_torque()
                self._positions = drv.read_positions()
                self._positions_sampled_ms = time.time_ns() / 1_000_000
            self.log(f"연결됨: {drv.description}")

        self._submit(_do, timeout=30)

    def disconnect(self) -> None:
        def _do():
            if self.driver is None:
                return
            self._motion = None
            try:
                self.driver.disconnect()
            finally:
                self.driver = None
                with self._state_lock:
                    self._positions = {}
                    self._positions_sampled_ms = None
                    self._torque = {}
                note = " (토크 해제됨)" if self.cfg.disable_torque_on_disconnect else ""
                self.log(f"연결 해제{note}")

        self._submit(_do)

    def set_torque(self, joints: list[str] | None, enabled: bool) -> None:
        def _do():
            self._ensure_connected()
            names = list(joints) if joints else list(self.driver.joint_names)
            unknown = set(names) - set(self.driver.joint_names)
            if unknown:
                raise ControllerError(f"알 수 없는 관절: {', '.join(unknown)}")
            if not enabled and self._motion is not None and self._motion.joints & set(names):
                self._motion = None
                self.log("토크 해제로 모션을 중단했습니다.", "warn")
            self.driver.set_torque(names, enabled)
            with self._state_lock:
                for j in names:
                    self._torque[j] = enabled
            label = "전체" if len(names) == len(self.driver.joint_names) else ", ".join(names)
            self.log(f"토크 {'ON' if enabled else 'OFF'}: {label}")

        self._submit(_do)

    def current_positions(self) -> dict[str, float]:
        def _do():
            self._ensure_connected()
            return dict(self._positions)

        return self._submit(_do)

    def move_to(self, joints: dict[str, float], speed: float = 30.0, label: str = "") -> None:
        """관절 목표로 이동 (speed: 최대 속도 대비 %)."""

        def _do():
            self._ensure_connected()
            if self._motion is not None and self._motion.kind not in ("jog", "cjog"):
                raise ControllerError("다른 모션이 실행 중입니다. 먼저 정지하세요.")
            target = {k: float(v) for k, v in joints.items() if k in self.driver.joint_names}
            if not target:
                raise ControllerError("목표 관절 값이 없습니다.")
            step = MotionStep(target, speed / 100.0, 0.0, None, label)
            self._start_motion(
                _Motion("move", iter([step]), set(target), dict(self._positions), extra={"label": label})
            )
            if label:
                self.log(f"이동 시작: {label} (속도 {speed:.0f}%)")

        self._submit(_do)

    def jog(self, joint: str, delta: float, speed: float = 30.0) -> None:
        def _do():
            self._ensure_connected()
            if joint not in self.driver.joint_names:
                raise ControllerError(f"알 수 없는 관절: {joint}")
            m = self._motion
            if m is not None and m.kind != "jog":
                raise ControllerError("재생/이동/직교 조그 중에는 관절 조그를 할 수 없습니다.")
            setpoint = dict(self._positions)
            base = self._positions[joint]
            if m is not None:  # 연속 조그: 이전 목표에 누적
                setpoint.update(m.setpoint)
                base = m.segment.end.get(joint, m.setpoint.get(joint, base)) if m.segment else m.setpoint.get(joint, base)
            target = self._clamp({joint: base + delta})
            step = MotionStep(target, speed / 100.0)
            self._start_motion(_Motion("jog", iter([step]), {joint}, setpoint))

        self._submit(_do)

    def play(self, program: Program, start_index: int = 0, loops: int = 1, step_mode: bool = False) -> None:
        """프로그램 재생. loops=0 이면 정지할 때까지 반복."""

        def _do():
            self._ensure_connected()
            if self._motion is not None:
                raise ControllerError("다른 모션이 실행 중입니다. 먼저 정지하세요.")
            wps = program.waypoints
            if not wps:
                raise ControllerError("웨이포인트가 없습니다. 먼저 티칭하세요.")
            if not 0 <= start_index < len(wps):
                raise ControllerError("시작 포인트 번호가 잘못되었습니다.")
            names = set(self.driver.joint_names)
            for i, wp in enumerate(wps):
                missing = names - set(wp.joints)
                if missing:
                    raise ControllerError(f"{i + 1}번 포인트({wp.name})에 관절 값이 없습니다: {', '.join(missing)}")

            motion = _Motion(
                "play",
                iter(()),
                names,
                dict(self._positions),
                step_mode=step_mode,
                loops=max(0, int(loops)),
                total=len(wps),
                program_name=program.name,
            )
            approach = self.cfg.approach_speed_ratio

            # MoveL 구간은 출발 전에 경로 전체를 미리 검증한다 (시작 포인트로의 접근은 항상 MoveJ)
            pairs = [(i - 1, i) for i in range(start_index + 1, len(wps))]
            if motion.loops != 1:
                pairs += [(i - 1, i) for i in range(1, start_index + 1)]
                pairs.append((len(wps) - 1, 0))
            for a, b in pairs:
                if wps[b].motion != "MoveL" or a == b:
                    continue
                q0 = self._clamp(wps[a].joints)
                q1 = self._clamp(wps[b].joints)
                try:
                    self._planner().validate(q0, q1)
                except PlanningError as e:
                    raise ControllerError(f"{b + 1}번 포인트({wps[b].name}) MoveL 불가: {e}") from e

            def gen() -> Iterator[MotionStep]:
                first = True
                loop = 0
                while motion.loops == 0 or loop < motion.loops:
                    motion.loop = loop + 1
                    for i in range(start_index if loop == 0 else 0, len(wps)):
                        wp = wps[i]
                        ratio = wp.speed / 100.0
                        kind = wp.motion
                        if first:  # 현재 위치 → 첫 포인트는 느리게, 관절 보간으로 접근
                            ratio = min(ratio, approach)
                            kind = "MoveJ"
                            first = False
                        yield MotionStep(dict(wp.joints), ratio, wp.dwell, i, wp.name, kind)
                    loop += 1

            motion.steps = gen()
            self._start_motion(motion)
            loops_txt = "무한 반복" if motion.loops == 0 else f"{motion.loops}회"
            mode_txt = ", 스텝 모드" if step_mode else ""
            self.log(f"재생 시작: {program.name} ({start_index + 1}번부터, {loops_txt}{mode_txt})")

        self._submit(_do)

    # ---------------------------------------------------------------- 기구학
    def pose_of(self, joints: dict[str, float]) -> dict[str, float]:
        if self.kin is None:
            raise ControllerError("기구학 모듈이 비활성화되어 있습니다.")
        return self.kin.pose(joints)

    def solve_ik(self, pose: dict[str, float], seed: dict[str, float]) -> dict[str, float]:
        """직교 목표 → 관절값. 실패하면 ControllerError."""
        if self.kin is None:
            raise ControllerError("기구학 모듈이 비활성화되어 있습니다.")
        full = {**self.kin.pose(seed), **{k: float(v) for k, v in pose.items() if k in POSE_KEYS}}
        problem = self.kin.check_workspace(full)
        if problem:
            raise ControllerError(problem)
        joints, info = self.kin.ik(full, seed)
        if not info["converged"]:
            raise ControllerError(
                f"도달할 수 없는 자세입니다 (오차 {info['pos_err_mm']:.1f} mm / {info['pitch_err_deg']:.1f}°). "
                "작업 공간 밖이거나 관절 한계에 걸립니다."
            )
        return joints

    def cart_jog(self, axis: str, delta: float, speed: float = 30.0) -> None:
        """베이스 좌표계 기준 직교 조그 (x/y/z: mm, pitch/roll: deg). 직선 경로로 이동."""

        def _do():
            self._ensure_connected()
            planner = self._planner()
            if axis not in POSE_KEYS:
                raise ControllerError(f"알 수 없는 축: {axis}")
            m = self._motion
            if m is not None and m.kind != "cjog":
                raise ControllerError("다른 모션이 실행 중입니다. 먼저 정지하세요.")
            if m is not None:  # 연속 조그: 이전 목표 자세에 누적
                start = {**self._positions, **m.setpoint}
                base = dict(m.extra["target_pose"])
            else:
                start = dict(self._positions)
                base = self.kin.pose(start)
            target = dict(base)
            target[axis] = base[axis] + delta
            try:
                seg = planner.plan_to_pose(start, target, speed / 100.0)
            except PlanningError as e:
                raise ControllerError(str(e)) from e
            step = MotionStep(seg.end, speed / 100.0, motion="MoveL", segment=seg)
            self._start_motion(
                _Motion("cjog", iter([step]), set(ARM_JOINTS), start, extra={"target_pose": target})
            )

        self._submit(_do)

    def cart_move(self, pose: dict[str, float], speed: float = 30.0, motion: str = "MoveL") -> None:
        """직교 목표 자세로 이동. MoveL = 툴 끝 직선, MoveJ = IK 후 관절 보간."""

        def _do():
            self._ensure_connected()
            planner = self._planner()
            if self._motion is not None and self._motion.kind not in ("jog", "cjog"):
                raise ControllerError("다른 모션이 실행 중입니다. 먼저 정지하세요.")
            start = dict(self._positions)
            p0 = self.kin.pose(start)
            target = {k: float(pose.get(k, p0[k])) for k in POSE_KEYS}
            label = "좌표 " + ", ".join(f"{k}={target[k]:.1f}" for k in POSE_KEYS)
            if motion == "MoveL":
                try:
                    seg = planner.plan_to_pose(start, target, speed / 100.0)
                except PlanningError as e:
                    raise ControllerError(str(e)) from e
                step = MotionStep(seg.end, speed / 100.0, label=label, motion="MoveL", segment=seg)
                mo = _Motion("move", iter([step]), set(ARM_JOINTS), start, extra={"label": label})
            else:
                joints = self.solve_ik(target, start)
                arm = {k: joints[k] for k in ARM_JOINTS}
                step = MotionStep(arm, speed / 100.0, label=label)
                mo = _Motion("move", iter([step]), set(arm), start, extra={"label": label})
            self._start_motion(mo)
            self.log(f"{motion} 시작: {label} (속도 {speed:.0f}%)")

        self._submit(_do)

    def pause(self) -> None:
        def _do():
            if self._motion is None:
                raise ControllerError("실행 중인 모션이 없습니다.")
            self._motion.paused = True
            self.log("일시정지")

        self._submit(_do)

    def resume(self) -> None:
        def _do():
            if self._motion is None:
                raise ControllerError("실행 중인 모션이 없습니다.")
            self._ensure_connected()
            self._ensure_torque(self._motion.joints)
            self._motion.paused = False
            self.log("재개")

        self._submit(_do)

    def stop(self) -> None:
        """모션 정지. 현재 목표 위치에서 그대로 유지(토크 유지)."""

        def _do():
            m = self._motion
            self._motion = None
            if m is not None:
                self.log("정지" if m.kind != "jog" else "조그 정지")

        self._submit(_do)

    def set_override(self, value: float) -> None:
        v = min(1.0, max(0.05, float(value)))

        def _do():
            self._override = v

        self._submit(_do)

    def hand_move(self, joint: str, value: float) -> None:
        """모의 로봇 전용: 토크가 꺼진 관절을 손으로 움직이는 것을 흉내."""

        def _do():
            self._ensure_connected()
            if not isinstance(self.driver, MockDriver):
                raise ControllerError("모의(Mock) 모드에서만 사용할 수 있습니다.")
            try:
                self.driver.hand_move(joint, value)
            except (KeyError, RuntimeError) as e:
                raise ControllerError(str(e)) from e

        self._submit(_do)

    # ================================================================ 상태
    def _publish(self) -> None:
        m = self._motion
        motion = None
        if m is not None:
            motion = {
                "kind": m.kind,
                "paused": m.paused,
                "step_mode": m.step_mode,
                "index": m.current.index if m.current else None,
                "label": m.current.label if m.current else "",
                "loop": m.loop,
                "loops": m.loops,
                "total": m.total,
                "program": m.program_name,
                "progress": (m.phase / m.segment.duration) if m.segment and m.segment.duration > 0 else 1.0,
                "dwell_left": max(0.0, m.dwell_left) if m.segment is None else 0.0,
            }
        connected = self.driver is not None and self.driver.is_connected
        pose = None
        if self.kin is not None and self._positions:
            try:
                pose = self.kin.pose(self._positions)
            except Exception:  # noqa: BLE001
                pose = None
        if not connected:
            mode = "disconnected"
        elif self._comm_errors > self.cfg.max_consecutive_errors:
            mode = "error"
        elif m is None:
            mode = "idle"
        elif m.kind == "play":
            mode = "paused" if m.paused else "playing"
        else:
            mode = "paused" if m.paused else "moving"

        with self._state_lock:
            self._state = {
                "connected": connected,
                "mock": self.cfg.mock,
                "driver": self.driver.description if self.driver else "",
                "port": self.port,
                "robot_id": self.robot_id,
                "mode": mode,
                "joint_names": list(JOINT_NAMES),
                "labels": JOINT_LABELS,
                "units": JOINT_UNITS,
                "positions": dict(self._positions),
                "positions_sampled_ms": self._positions_sampled_ms,
                "pose": pose,
                "kinematics": self._kin_info,
                "setpoint": dict(m.setpoint) if m else None,
                "torque": dict(self._torque),
                "limits": {k: list(v) for k, v in self._limits.items()},
                "override": self._override,
                "motion": motion,
                "comm_errors": self._comm_errors,
                "last_error": self._last_error if self._comm_errors else "",
                "loop_hz": round(self._loop_hz, 1),
                "events": list(self._events)[-50:],
            }

    def state(self) -> dict:
        with self._state_lock:
            return dict(self._state)
