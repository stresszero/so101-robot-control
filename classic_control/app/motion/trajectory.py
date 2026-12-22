"""관절 공간 궤적 생성.

두 관절 벡터 사이를 5차 다항식(quintic, 시작·끝 속도/가속도 0)으로 보간한다.
모든 관절이 같은 시간에 출발·도착(동기화)하며, 가장 오래 걸리는 관절이 전체 시간을 결정한다.

향후 직교 공간(MoveL) 모션을 추가할 때는 같은 `Segment` 프로토콜(duration, sample(t))을
구현하는 클래스를 만들어(예: 직선 보간 + IK) 제어기에 넘기면 된다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

# quintic s(τ)=10τ³-15τ⁴+6τ⁵ 의 최대 속도는 평균 속도의 1.875 배
QUINTIC_PEAK_RATIO = 1.875


def quintic(tau: float) -> float:
    tau = min(1.0, max(0.0, tau))
    return tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))


class Segment(Protocol):
    duration: float

    def sample(self, t: float) -> dict[str, float]: ...


@dataclass
class JointSegment:
    start: dict[str, float]
    end: dict[str, float]
    duration: float

    def sample(self, t: float) -> dict[str, float]:
        s = 1.0 if self.duration <= 0 else quintic(t / self.duration)
        return {k: self.start[k] + (self.end[k] - self.start[k]) * s for k in self.end}


def segment_duration(
    start: dict[str, float],
    end: dict[str, float],
    max_speeds: dict[str, float],
    speed_ratio: float,
    min_duration: float = 0.3,
) -> float:
    """최대(피크) 관절 속도가 max_speed × speed_ratio 를 넘지 않도록 하는 이동 시간."""
    ratio = min(1.0, max(0.01, speed_ratio))
    t = 0.0
    for k in end:
        v = max(1e-6, max_speeds[k] * ratio)
        t = max(t, QUINTIC_PEAK_RATIO * abs(end[k] - start[k]) / v)
    return max(t, min_duration)


def plan_joint_segment(
    start: dict[str, float],
    end: dict[str, float],
    max_speeds: dict[str, float],
    speed_ratio: float,
    min_duration: float = 0.3,
) -> JointSegment:
    end = {k: float(v) for k, v in end.items()}
    start = {k: float(start[k]) for k in end}
    return JointSegment(start, end, segment_duration(start, end, max_speeds, speed_ratio, min_duration))
