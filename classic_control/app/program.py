"""티칭 프로그램(웨이포인트 목록) 데이터 모델과 파일 저장소.

프로그램은 programs/<이름>.json 으로 저장된다.

웨이포인트 저장 규칙:
- joints : 기준값(티칭한 관절값). 재생은 항상 이 값에 정확히 도착한다.
- pose   : joints 의 순기구학 결과 (x, y, z mm / pitch, roll, yaw deg). 표시·편집용으로 함께 저장.
           좌표를 편집하면 IK 로 joints 를 다시 계산한다.
- motion : 이 포인트로 가는 방법. "MoveJ" = 관절 보간, "MoveL" = 툴 끝 직선 보간.
- kind   : 예약 필드 (현재 항상 "joint").
"""

from __future__ import annotations

import re
import threading
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PROGRAM_FORMAT_VERSION = 1


def _new_id() -> str:
    return uuid.uuid4().hex[:8]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Waypoint(BaseModel):
    id: str = Field(default_factory=_new_id)
    name: str = ""
    kind: Literal["joint"] = "joint"
    motion: Literal["MoveJ", "MoveL"] = "MoveJ"
    joints: dict[str, float]
    pose: dict[str, float] | None = None
    speed: float = Field(50.0, ge=1.0, le=100.0, description="최대 속도 대비 % ")
    dwell: float = Field(0.0, ge=0.0, le=600.0, description="도착 후 대기 시간 (s)")


class Program(BaseModel):
    format_version: int = PROGRAM_FORMAT_VERSION
    name: str = "새 프로그램"
    description: str = ""
    created: str = Field(default_factory=_now)
    updated: str = Field(default_factory=_now)
    waypoints: list[Waypoint] = Field(default_factory=list)


_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_filename(name: str) -> str:
    name = _INVALID_CHARS.sub("_", name).strip().strip(".")
    if not name:
        raise ValueError("프로그램 이름이 비어 있습니다.")
    return name[:100]


class ProgramStore:
    """programs 폴더의 JSON 파일 관리."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.dir / f"{safe_filename(name)}.json"

    def list(self) -> list[dict]:
        items = []
        for p in sorted(self.dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                prog = Program.model_validate_json(p.read_text(encoding="utf-8"))
                count = len(prog.waypoints)
            except Exception:  # noqa: BLE001
                count = None
            items.append(
                {
                    "name": p.stem,
                    "waypoints": count,
                    "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )
        return items

    def load(self, name: str) -> Program:
        path = self._path(name)
        if not path.exists():
            raise FileNotFoundError(f"프로그램이 없습니다: {name}")
        return Program.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, program: Program) -> str:
        program.updated = _now()
        path = self._path(program.name)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(program.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)
        return path.stem

    def delete(self, name: str) -> None:
        path = self._path(name)
        if not path.exists():
            raise FileNotFoundError(f"프로그램이 없습니다: {name}")
        path.unlink()


class ProgramEditor:
    """현재 편집 중인 프로그램 (메모리). 여러 브라우저 탭이 같은 프로그램을 본다."""

    def __init__(self, pose_fn: Callable[[dict[str, float]], dict[str, float]] | None = None) -> None:
        self._lock = threading.Lock()
        self.program = Program()
        self.version = 0  # 변경될 때마다 증가 → UI 가 다시 불러옴
        self.dirty = False
        self._pose_fn = pose_fn

    def _pose(self, joints: dict[str, float]) -> dict[str, float] | None:
        if self._pose_fn is None:
            return None
        try:
            return {k: round(v, 2) for k, v in self._pose_fn(joints).items()}
        except Exception:  # noqa: BLE001
            return None

    def _touch(self, dirty: bool = True) -> None:
        self.version += 1
        self.dirty = dirty

    def snapshot(self) -> Program:
        with self._lock:
            return self.program.model_copy(deep=True)

    def replace(self, program: Program, dirty: bool = False) -> None:
        with self._lock:
            for wp in program.waypoints:  # 기구학 설정이 바뀌었을 수 있으므로 자세를 다시 계산
                wp.pose = self._pose(wp.joints)
            self.program = program
            self._touch(dirty)

    def mark_saved(self, name: str) -> None:
        with self._lock:
            self.program.name = name
            self._touch(False)

    def set_meta(self, name: str | None, description: str | None) -> None:
        with self._lock:
            if name is not None:
                self.program.name = name
            if description is not None:
                self.program.description = description
            self._touch()

    def _index(self, wp_id: str) -> int:
        for i, wp in enumerate(self.program.waypoints):
            if wp.id == wp_id:
                return i
        raise KeyError(f"웨이포인트가 없습니다: {wp_id}")

    def get(self, wp_id: str) -> Waypoint:
        with self._lock:
            return self.program.waypoints[self._index(wp_id)].model_copy(deep=True)

    def add(self, joints: dict[str, float], name: str = "", speed: float = 50.0, dwell: float = 0.0,
            index: int | None = None, motion: str = "MoveJ") -> Waypoint:
        with self._lock:
            wps = self.program.waypoints
            if not name:
                used = {w.name for w in wps}
                n = len(wps) + 1
                while f"P{n}" in used:
                    n += 1
                name = f"P{n}"
            rounded = {k: round(v, 3) for k, v in joints.items()}
            wp = Waypoint(name=name, joints=rounded, speed=speed, dwell=dwell, motion=motion,
                          pose=self._pose(rounded))
            if index is None or index >= len(wps):
                wps.append(wp)
            else:
                wps.insert(max(0, index), wp)
            self._touch()
            return wp

    def update(self, wp_id: str, **fields) -> Waypoint:
        with self._lock:
            i = self._index(wp_id)
            data = self.program.waypoints[i].model_dump()
            for k, v in fields.items():
                if v is None:
                    continue
                if k == "joints":
                    data["joints"] = {**data["joints"], **{j: round(float(x), 3) for j, x in v.items()}}
                    data["pose"] = self._pose(data["joints"])
                else:
                    data[k] = v
            wp = Waypoint.model_validate(data)
            self.program.waypoints[i] = wp
            self._touch()
            return wp

    def delete(self, wp_id: str) -> None:
        with self._lock:
            del self.program.waypoints[self._index(wp_id)]
            self._touch()

    def move(self, wp_id: str, offset: int) -> None:
        with self._lock:
            wps = self.program.waypoints
            i = self._index(wp_id)
            j = max(0, min(len(wps) - 1, i + offset))
            wps.insert(j, wps.pop(i))
            self._touch()

    def duplicate(self, wp_id: str) -> Waypoint:
        with self._lock:
            i = self._index(wp_id)
            src = self.program.waypoints[i]
            wp = Waypoint(**{**src.model_dump(), "id": _new_id(), "name": f"{src.name} 복사"})
            self.program.waypoints.insert(i + 1, wp)
            self._touch()
            return wp
