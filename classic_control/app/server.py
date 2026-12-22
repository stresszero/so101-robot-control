"""FastAPI 웹 서버: REST API + WebSocket 상태 스트림 + 정적 웹 UI."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from typing import Literal

from .config import BASE_DIR, JOINT_NAMES, AppConfig
from .controller import ControllerError, RobotController
from .kinematics import ARM_JOINTS, KinematicsSettings, SO101Kinematics
from .program import Program, ProgramEditor, ProgramStore

logger = logging.getLogger(__name__)
STATIC_DIR = BASE_DIR / "static"


# ------------------------------------------------------------------ 요청 모델
class ConnectReq(BaseModel):
    port: str | None = None
    robot_id: str | None = None


class TorqueReq(BaseModel):
    joints: list[str] | None = None  # None = 전체
    enabled: bool


class MoveReq(BaseModel):
    joints: dict[str, float]
    speed: float = Field(30.0, ge=1, le=100)


class JogReq(BaseModel):
    joint: str
    delta: float = Field(..., ge=-90, le=90)
    speed: float = Field(30.0, ge=1, le=100)


class RecordReq(BaseModel):
    name: str = ""
    speed: float = Field(50.0, ge=1, le=100)
    dwell: float = Field(0.0, ge=0, le=600)
    index: int | None = None  # None = 맨 뒤
    motion: Literal["MoveJ", "MoveL"] = "MoveJ"


class WaypointPatch(BaseModel):
    name: str | None = None
    speed: float | None = Field(None, ge=1, le=100)
    dwell: float | None = Field(None, ge=0, le=600)
    joints: dict[str, float] | None = None
    motion: Literal["MoveJ", "MoveL"] | None = None
    pose: dict[str, float] | None = None  # x,y,z,pitch,roll 중 일부 → IK 로 joints 재계산


class CartJogReq(BaseModel):
    axis: Literal["x", "y", "z", "pitch", "roll"]
    delta: float = Field(..., ge=-100, le=100)
    speed: float = Field(30.0, ge=1, le=100)


class CartMoveReq(BaseModel):
    pose: dict[str, float]
    speed: float = Field(30.0, ge=1, le=100)
    motion: Literal["MoveJ", "MoveL"] = "MoveL"


class IKReq(BaseModel):
    pose: dict[str, float]
    seed: dict[str, float] | None = None


class FKReq(BaseModel):
    joints: dict[str, float]


class ReorderReq(BaseModel):
    offset: int


class GotoReq(BaseModel):
    speed: float | None = Field(None, ge=1, le=100)


class PlayReq(BaseModel):
    start_index: int = 0
    loops: int = Field(1, ge=0, le=100000)
    step_mode: bool = False


class OverrideReq(BaseModel):
    value: float = Field(..., ge=0.05, le=1.0)


class MetaReq(BaseModel):
    name: str | None = None
    description: str | None = None


class SaveReq(BaseModel):
    name: str | None = None


class NameReq(BaseModel):
    name: str


class HandMoveReq(BaseModel):
    joint: str
    value: float


# ------------------------------------------------------------------ 앱 생성
def create_app(cfg: AppConfig) -> FastAPI:
    kin = SO101Kinematics(KinematicsSettings.load(cfg.kinematics_file)) if cfg.enable_kinematics else None
    ctrl = RobotController(cfg, kin)
    editor = ProgramEditor(kin.pose if kin else None)
    store = ProgramStore(cfg.programs_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ctrl.start()
        yield
        ctrl.shutdown()

    app = FastAPI(title="SO-101 Joint Teaching", lifespan=lifespan)
    app.state.ctrl = ctrl
    app.state.editor = editor
    app.state.store = store

    def run(fn, *args, **kwargs):
        """제어기 호출을 감싸 사용자 오류를 400 으로 돌려준다."""
        try:
            return fn(*args, **kwargs)
        except ControllerError as e:
            raise HTTPException(400, str(e)) from e
        except (KeyError, FileNotFoundError, ValueError) as e:
            raise HTTPException(400, str(e).strip("'\"")) from e
        except TimeoutError as e:
            raise HTTPException(504, "로봇 제어기가 응답하지 않습니다.") from e
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("요청 처리 실패")
            ctrl.log(f"오류: {e}", "error")
            raise HTTPException(500, str(e)) from e

    def program_payload() -> dict:
        return {
            "program": editor.snapshot().model_dump(),
            "version": editor.version,
            "dirty": editor.dirty,
        }

    # ---------------------------------------------------------- 페이지
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # ---------------------------------------------------------- 로봇
    @app.get("/api/state")
    def get_state():
        return ctrl.state()

    @app.get("/api/ports")
    def list_ports():
        try:
            from serial.tools import list_ports

            return [{"device": p.device, "description": p.description} for p in list_ports.comports()]
        except Exception:  # noqa: BLE001
            return []

    @app.post("/api/connect")
    def connect(req: ConnectReq):
        run(ctrl.connect, req.port, req.robot_id)
        return {"ok": True}

    @app.post("/api/disconnect")
    def disconnect():
        run(ctrl.disconnect)
        return {"ok": True}

    @app.post("/api/torque")
    def torque(req: TorqueReq):
        run(ctrl.set_torque, req.joints, req.enabled)
        return {"ok": True}

    @app.post("/api/move")
    def move(req: MoveReq):
        run(ctrl.move_to, req.joints, req.speed, "직접 입력 목표")
        return {"ok": True}

    @app.post("/api/jog")
    def jog(req: JogReq):
        run(ctrl.jog, req.joint, req.delta, req.speed)
        return {"ok": True}

    @app.post("/api/stop")
    def stop():
        run(ctrl.stop)
        return {"ok": True}

    @app.post("/api/pause")
    def pause():
        run(ctrl.pause)
        return {"ok": True}

    @app.post("/api/resume")
    def resume():
        run(ctrl.resume)
        return {"ok": True}

    @app.post("/api/override")
    def override(req: OverrideReq):
        run(ctrl.set_override, req.value)
        return {"ok": True}

    @app.post("/api/play")
    def play(req: PlayReq):
        run(ctrl.play, editor.snapshot(), req.start_index, req.loops, req.step_mode)
        return {"ok": True}

    # ---------------------------------------------------------- 기구학 (직교 좌표)
    @app.post("/api/cart/jog")
    def cart_jog(req: CartJogReq):
        run(ctrl.cart_jog, req.axis, req.delta, req.speed)
        return {"ok": True}

    @app.post("/api/cart/move")
    def cart_move(req: CartMoveReq):
        run(ctrl.cart_move, req.pose, req.speed, req.motion)
        return {"ok": True}

    @app.post("/api/kin/fk")
    def fk(req: FKReq):
        return run(ctrl.pose_of, req.joints)

    @app.post("/api/kin/ik")
    def ik(req: IKReq):
        seed = req.seed or ctrl.state().get("positions") or {j: 0.0 for j in JOINT_NAMES}
        joints = run(ctrl.solve_ik, req.pose, seed)
        return {"joints": joints, "pose": run(ctrl.pose_of, joints)}

    @app.post("/api/mock/hand_move")
    def hand_move(req: HandMoveReq):
        run(ctrl.hand_move, req.joint, req.value)
        return {"ok": True}

    # ---------------------------------------------------------- 현재 프로그램 편집
    @app.get("/api/program")
    def get_program():
        return program_payload()

    @app.post("/api/program/new")
    def new_program(req: MetaReq):
        editor.replace(Program(name=req.name or "새 프로그램", description=req.description or ""))
        ctrl.log("새 프로그램을 만들었습니다.")
        return program_payload()

    @app.put("/api/program/meta")
    def set_meta(req: MetaReq):
        editor.set_meta(req.name, req.description)
        return program_payload()

    @app.post("/api/program/waypoints")
    def record(req: RecordReq):
        joints = run(ctrl.current_positions)
        wp = editor.add(joints, req.name, req.speed, req.dwell, req.index, req.motion)
        ctrl.log(f"티칭: {wp.name} 저장")
        return {"waypoint": wp.model_dump(), **program_payload()}

    @app.patch("/api/program/waypoints/{wp_id}")
    def patch_waypoint(wp_id: str, req: WaypointPatch):
        fields = req.model_dump(exclude={"pose"})
        if req.pose:
            wp = run(editor.get, wp_id)
            solved = run(ctrl.solve_ik, req.pose, wp.joints)
            fields["joints"] = {**(fields.get("joints") or {}), **{k: solved[k] for k in ARM_JOINTS}}
        run(editor.update, wp_id, **fields)
        return program_payload()

    @app.post("/api/program/waypoints/{wp_id}/retouch")
    def retouch(wp_id: str):
        joints = run(ctrl.current_positions)
        wp = run(editor.update, wp_id, joints=joints)
        ctrl.log(f"티칭: {wp.name} 현재 위치로 갱신")
        return program_payload()

    @app.post("/api/program/waypoints/{wp_id}/duplicate")
    def duplicate(wp_id: str):
        run(editor.duplicate, wp_id)
        return program_payload()

    @app.post("/api/program/waypoints/{wp_id}/move")
    def reorder(wp_id: str, req: ReorderReq):
        run(editor.move, wp_id, req.offset)
        return program_payload()

    @app.delete("/api/program/waypoints/{wp_id}")
    def delete_waypoint(wp_id: str):
        wp = run(editor.get, wp_id)
        run(editor.delete, wp_id)
        ctrl.log(f"포인트 삭제: {wp.name}")
        return program_payload()

    @app.post("/api/program/waypoints/{wp_id}/goto")
    def goto(wp_id: str, req: GotoReq):
        wp = run(editor.get, wp_id)
        run(ctrl.move_to, wp.joints, req.speed or min(wp.speed, 50.0), wp.name)
        return {"ok": True}

    # ---------------------------------------------------------- 파일 저장/불러오기
    @app.get("/api/programs")
    def list_programs():
        return store.list()

    @app.post("/api/programs/save")
    def save_program(req: SaveReq):
        prog = editor.snapshot()
        if req.name:
            prog.name = req.name
        name = run(store.save, prog)
        editor.mark_saved(name)
        ctrl.log(f"저장됨: programs/{name}.json")
        return program_payload()

    @app.post("/api/programs/load")
    def load_program(req: NameReq):
        prog = run(store.load, req.name)
        editor.replace(prog)
        ctrl.log(f"불러옴: {req.name} ({len(prog.waypoints)}개 포인트)")
        return program_payload()

    @app.delete("/api/programs/{name}")
    def delete_program(name: str):
        run(store.delete, name)
        ctrl.log(f"파일 삭제: {name}")
        return {"ok": True}

    # ---------------------------------------------------------- 상태 스트림
    @app.websocket("/ws")
    async def ws_state(ws: WebSocket):
        await ws.accept()
        period = 1.0 / cfg.state_push_hz
        try:
            while True:
                state = ctrl.state()
                state["program_version"] = editor.version
                state["program_dirty"] = editor.dirty
                await ws.send_text(json.dumps(state))
                await asyncio.sleep(period)
        except (WebSocketDisconnect, RuntimeError):
            pass
        except Exception:  # noqa: BLE001
            logger.debug("websocket closed", exc_info=True)

    return app
