"""로봇 드라이버 추상 인터페이스.

제어기(controller)는 이 인터페이스만 사용한다. 실제 SO-101(lerobot) 드라이버와
모의(mock) 드라이버가 같은 인터페이스를 구현하므로, 하드웨어 없이도 UI/재생 로직을 시험할 수 있다.

주의: 모든 메서드는 제어 스레드 한 곳에서만 호출된다(직렬 버스는 스레드 안전하지 않음).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable


class RobotDriver(ABC):
    joint_names: list[str]

    @abstractmethod
    def connect(self) -> None:
        """연결하고, 현재 자세를 유지한 채 토크를 켠 상태로 둔다."""

    @abstractmethod
    def disconnect(self) -> None: ...

    @property
    @abstractmethod
    def is_connected(self) -> bool: ...

    @abstractmethod
    def read_positions(self) -> dict[str, float]:
        """현재 관절 값 (몸체: deg, 그리퍼: 0~100)."""

    @abstractmethod
    def write_goals(self, goals: dict[str, float]) -> None:
        """목표 관절 값을 보낸다. 일부 관절만 보낼 수 있다."""

    @abstractmethod
    def set_torque(self, joints: Iterable[str], enabled: bool) -> None:
        """토크 on/off. 켤 때는 목표값을 현재값으로 먼저 맞춰서 튀는 동작이 없어야 한다."""

    @abstractmethod
    def read_torque(self) -> dict[str, bool]: ...

    @abstractmethod
    def joint_limits(self) -> dict[str, tuple[float, float]]:
        """관절별 (하한, 상한). 캘리브레이션 범위 기준."""

    @property
    def description(self) -> str:
        return self.__class__.__name__
