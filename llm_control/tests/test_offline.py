"""로봇, 카메라, API 없이 좌표 계산과 LLM 실행 흐름을 확인한다: python -m pytest tests -q"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import run  # noqa: E402
from agent.arm import CONFIG, READY, KinematicsSettings, SO101Kinematics  # noqa: E402
from agent.container import _circle, insert_plan, measure  # noqa: E402
from agent.vision import TableView, fit_projection  # noqa: E402


@pytest.fixture
def view():
    """책상 위 900 mm에서 비스듬히 내려다보는 가상의 top 카메라."""
    tilt, eye = math.radians(25), np.array([600.0, 0.0, 900.0])
    forward = np.array([-math.sin(tilt), 0, -math.cos(tilt)])
    right = np.array([0.0, 1.0, 0.0])
    R = np.stack([right, np.cross(forward, right), forward])
    K = np.array([[900.0, 0, 390], [0, 900, 360], [0, 0, 1]])
    out = TableView.__new__(TableView)
    out.P, out.table_z = K @ np.column_stack([R, -R @ eye]), 5.0
    return out


def test_projection_fit(view):
    xyz = np.random.default_rng(0).uniform([150, -200, 5], [350, 200, 120], (14, 3))
    fitted = TableView.__new__(TableView)
    fitted.P = fit_projection(np.array([[*view.project(*p), *p] for p in xyz]))
    fitted.table_z = 5.0
    assert fitted.locate(*view.project(250, 80, 25), 20) == pytest.approx((250, 80), abs=0.1)


def test_measure_container_and_plan(view):
    rim, base = _circle(view, 240, 60, 5 + 90, 40), _circle(view, 240, 60, 5, 34)
    ends = [rim[rim[:, 0].argmin()], rim[rim[:, 0].argmax()], rim[rim[:, 1].argmin()], rim[rim[:, 1].argmax()]]
    cup = measure(view, ends, base[base[:, 1].argmax()], 0.85)
    assert (cup["x"], cup["y"], cup["height"]) == pytest.approx((240, 60, 90), abs=3)
    kin = SO101Kinematics(KinematicsSettings())
    plan = insert_plan(kin, READY, CONFIG["workspace_mm"], 5.0, cup, [(70, 0, 0), (-70, 0, 0)], 10)
    assert "ok" in plan


class FakeArm:
    """명령을 기록만 하는 팔."""

    holding, max_lag = False, 0.0

    def __init__(self):
        self.done = []

    def move_to(self, **target):
        self.done.append(target)
        return {"x": 0.0, "y": 0.0, "z": 0.0} | target

    def gripper(self, percent):
        self.done.append(percent)
        return {"opening_percent": percent, "contact": False}  # 언제나 빈손

    def dropped(self):
        return False


def reply(name, **args):
    return {"usage": {}, "output": [{"type": "function_call", "name": name, "call_id": "c",
                                     "arguments": json.dumps(args)}]}


def test_loop_skips_rest_after_empty_grasp(view, monkeypatch):
    step = dict.fromkeys(("x", "y", "z", "pitch", "roll", "gripper"))
    replies = [reply("act", steps=[step | {"z": 20, "gripper": 0}, step | {"z": 200}]), reply("done", evidence="확인")]
    seen = []

    def ask(history, instructions):
        seen.append(json.dumps(history, ensure_ascii=False))
        return replies.pop(0)

    monkeypatch.setattr(run, "ask", ask)
    arm = FakeArm()
    session = run.Session(arm, None, view, None)
    session.observe = lambda result=None: [{"type": "input_text", "text": json.dumps(result, ensure_ascii=False)}]
    summary = {"calls": 0, "cost_usd": 0.0, "outcome": ""}
    run.loop(session, "시험", True, lambda **_: None, summary)
    assert arm.done == [{"z": 20}, 0]  # 빈손이면 뒤의 들기는 실행하지 않는다
    assert "skipped" in seen[1]
    assert summary["outcome"] == "done: 확인"
