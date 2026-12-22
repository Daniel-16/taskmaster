"""Chosen goal + current layout -> validated plan -> the simulated arm runs it.

Everything about *how* the arm moves (inverse kinematics, grasping, checking each
step) is lang2act's. This file only sets up the table, writes the plan, and reads
back where the blocks really ended up.
"""

from __future__ import annotations

from typing import Any

import mujoco
from lang2act.executor import Executor
from lang2act.planner import Plan, validate_plan
from lang2act.robot import Robot
from lang2act.scene import CUBE_HALF, object_pos
from lang2act.skills import Skills

from .goals import BOWL, BOWL_RADIUS, Layout, distance


def read_layout(robot: Robot) -> dict[str, tuple[float, float]]:
    """Where everything really is, straight from the simulator."""
    out = {}
    for name, obj in robot.info.objects.items():
        x, y, _ = object_pos(robot.model, robot.data, obj.body)
        out[name] = (float(x), float(y))
    return out


def set_layout(robot: Robot, layout: Layout) -> None:
    """Reset the simulator and put the blocks and bowl where ``layout`` says."""
    model, data = robot.model, robot.data
    if set(layout) != set(robot.info.objects):
        raise ValueError(f"layout has {sorted(layout)}, scene has {sorted(robot.info.objects)}")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    model.body(BOWL).pos[:2] = layout[BOWL]
    for name in robot.info.cubes:
        in_bowl = distance(layout[name], layout[BOWL]) <= BOWL_RADIUS
        z = CUBE_HALF + (0.0101 if in_bowl else 0.0001)
        data.joint(f"{name}_free").qpos[:] = [*layout[name], z, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    robot.settle(0.3)


def pick_and_place(subject: str, **place: Any) -> dict[str, Any]:
    """lang2act's standard five steps, as the dictionary ``validate_plan`` expects."""
    return {
        "status": "plan",
        "steps": [
            {"skill": "move_to", "target": subject, "offset_z": 0.15},
            {"skill": "grasp", "target": subject},
            {"skill": "lift", "height": 0.15},
            {"skill": "place", **place},
            {"skill": "release"},
        ],
    }


def run_plan(robot: Robot, plan: Plan, skills: Skills | None = None) -> tuple[bool, str]:
    """Run a validated plan. Returns (every step worked, "step: reason" if not)."""
    records = Executor(robot, skills or Skills(robot)).run(plan)
    for record in records:
        if not record.ok:
            return False, f"{record.skill}: {record.reason}"
    return True, ""


__all__ = ["pick_and_place", "read_layout", "run_plan", "set_layout", "validate_plan"]
