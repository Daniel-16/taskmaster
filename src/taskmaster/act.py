"""Chosen goal + current layout -> validated plan -> the simulated arm runs it.

Everything about *how* the arm moves (working out joint angles, grasping, checking
each step) is lang2act's. This file decides WHERE the block should go, writes the
plan, and checks at the end that the table really looks the way it should.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np
from lang2act.executor import Executor
from lang2act.planner import Plan, validate_plan
from lang2act.robot import Robot
from lang2act.scene import CUBE_HALF, HOME_QPOS, ObjectInfo, SceneInfo, object_pos
from lang2act.skills import RELATIONS, SkillResult, Skills

from .arrange import Arrangement
from .ask import Decision
from .goals import (
    ARRANGEMENT,
    AT_RADIUS,
    BOWL,
    BOWL_RADIUS,
    Goal,
    Layout,
    Spot,
    distance,
    grid,
    is_free,
    nice,
    satisfied,
)

#: Name the plan uses for "the position we chose". lang2act's validator only
#: accepts names it knows, so the spot is presented to it as one more place.
SPOT = "spot"
#: The gripper's fingers need room beside the block, so the arm keeps blocks
#: further apart than a person's hand would need to.
ARM_CLEARANCE = 0.08
#: Aim this far inside a goal's boundary, so a small slip does not undo it.
AIM_MARGIN = 0.015
#: How far from the reference to put a block that should be "near" it.
NEAR_AIM = 0.10
#: A block that was copied, or put into an arrangement, must end this close to its spot.
COPIED = 0.02


# --------------------------------------------------------------------------- #
# The simulated table
# --------------------------------------------------------------------------- #


def read_layout(robot: Robot) -> dict[str, Spot]:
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
        z = _resting_height(name, layout) + 0.0001
        data.joint(f"{name}_free").qpos[:] = [*layout[name], z, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    robot.settle(0.3)


def _resting_height(name: str, layout: Layout) -> float:
    """Height of a block's centre: a little higher when it sits in the bowl."""
    in_bowl = BOWL in layout and distance(layout[name], layout[BOWL]) <= BOWL_RADIUS
    return CUBE_HALF + (0.01 if in_bowl else 0.0)


# --------------------------------------------------------------------------- #
# lang2act's skills, plus "place it exactly here"
# --------------------------------------------------------------------------- #


class TaskSkills(Skills):
    """lang2act's five skills, extended so ``place`` can aim at any position.

    ``seen`` is where we believe things are (for example, from the camera). The arm
    reaches for that, not for the truth, so a bad picture causes a real miss.
    """

    def __init__(self, robot: Robot, spot: Spot | None = None, seen: Layout | None = None) -> None:
        super().__init__(robot, pose_source=self._believed)
        self.spot = spot
        self.seen: dict[str, Spot] = dict(seen or {})

    def _believed(self, name: str) -> tuple[float, float, float] | None:
        if name not in self.seen:
            return None  # lang2act then reads the simulator
        z = 0.0 if name == BOWL else _resting_height(name, self.seen)
        return (*self.seen[name], z)

    def grasp(self, target: str, **kwargs: Any) -> SkillResult:
        result = super().grasp(target, **kwargs)
        if result.ok:
            self.seen.pop(target, None)  # it is in our hand now, not where we saw it
        return result

    def _place_goal(
        self, target: str | None, relation: str | None, reference: str | None
    ) -> tuple[np.ndarray | None, float, str]:
        if target != SPOT:
            return super()._place_goal(target, relation, reference)
        if self.spot is None:
            return None, 0.0, SPOT
        z = self.info.table_z + CUBE_HALF + self.GRASP_Z + self.DROP_GAP
        return np.array([*self.spot, z]), AT_RADIUS - 0.01, SPOT


# --------------------------------------------------------------------------- #
# Goal -> where to put the block
# --------------------------------------------------------------------------- #


def ideal_spot(goal: Goal, layout: Layout) -> Spot:
    """Where we would put the block if the table were empty."""
    if goal.kind == "at_position":
        assert goal.spot is not None
        return goal.spot
    x, y = layout[goal.anchor]
    if goal.kind in RELATIONS:
        dx, dy = RELATIONS[goal.kind]  # lang2act's 12 cm
        return x + dx, y + dy
    if goal.kind == "near":  # on the side the block is already on
        here = layout[goal.subject]
        scale = NEAR_AIM / max(distance(here, (x, y)), 1e-6)
        return x + (here[0] - x) * scale, y + (here[1] - y) * scale
    return x, y


def possible_spots(goal: Goal, layout: Layout) -> list[Spot]:
    """Free spots that comfortably satisfy ``goal``, the most natural one first."""
    ideal = ideal_spot(goal, layout)
    spots = [ideal]
    if goal.kind != "at_position":  # "exactly there" has no second choice
        spots += sorted(grid(), key=lambda s: distance(s, ideal))
    return [
        s
        for s in spots
        if satisfied(goal, {**layout, goal.subject: s}, slack=-AIM_MARGIN)
        and is_free(s, layout, goal.subject, clearance=ARM_CLEARANCE)
        and (goal.kind == "in_bowl" or distance(s, layout.get(BOWL, (9, 9))) > BOWL_RADIUS)
    ]


def can_reach(robot: Robot, spot: Spot) -> bool:
    """Is there any set of joint angles that puts the gripper there, low and high?"""
    return all(
        robot.solve_ik((*spot, z), seed_qpos=HOME_QPOS).ok for z in (CUBE_HALF, Skills.CARRY_Z)
    )


# --------------------------------------------------------------------------- #
# Goal -> plan -> action
# --------------------------------------------------------------------------- #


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


@dataclass(frozen=True)
class Outcome:
    """What happened. ``ok`` means the goal is true on the real (simulated) table."""

    status: str
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("done", "already_done")


def achieve(
    robot: Robot,
    decision: Decision,
    seen: Mapping[str, Spot] | None = None,
    learned: Mapping[str, Arrangement] | None = None,
) -> Outcome:
    """Make the decided goal true, or explain why not. Never raises, never guesses.

    ``learned`` holds the arrangements that the person taught, by name.

    Statuses: done, already_done, not_clear, missing, blocked, out_of_reach,
    arm_failed. The arm only moves for "done" and "arm_failed".
    """
    goal = decision.goal
    if decision.status != "clear" or goal is None:
        return Outcome("not_clear", decision.reason or "The goal is not settled yet.")

    layout = dict(seen) if seen is not None else read_layout(robot)
    if goal.kind == ARRANGEMENT:
        return _arrange(robot, goal, layout, (learned or {}).get(str(goal.shape)), seen)
    needed = [goal.subject] + ([goal.anchor] if goal.kind != "at_position" else [])
    missing = [name for name in needed if name not in layout or name not in robot.info.objects]
    if missing:
        return Outcome("missing", f"I cannot see the {' or the '.join(nice(m) for m in missing)}.")
    if satisfied(goal, layout):
        return Outcome("already_done", f"{goal} is already true, so I left it alone.")

    if not can_reach(robot, layout[goal.subject]):
        return Outcome("out_of_reach", f"I cannot reach the {nice(goal.subject)} block.")
    spots = possible_spots(goal, layout)
    if not spots:
        return Outcome("blocked", f"There is no free space to put {goal}.")
    spot = next((s for s in spots if can_reach(robot, s)), None)
    if spot is None:
        return Outcome("out_of_reach", f"I cannot reach anywhere that would put {goal}.")

    plan = make_plan(goal, robot.info)
    steps_ok, reason = run_plan(robot, plan, TaskSkills(robot, spot, seen))
    if satisfied(goal, read_layout(robot)):  # the table decides, not the arm
        return Outcome("done", reason)
    return Outcome("arm_failed", reason or "every step passed but the goal is not true")


def _arrange(
    robot: Robot,
    goal: Goal,
    layout: Layout,
    model: Arrangement | None,
    seen: Mapping[str, Spot] | None,
) -> Outcome:
    """Like ``achieve``, for a goal that was learned. The model says where the block goes."""
    if model is None:
        return Outcome("not_clear", f"Nobody has taught me {goal.shape} yet: taskmaster learn")
    missing = [name for name in robot.info.cubes if name not in layout]
    if missing or goal.subject not in robot.info.cubes:
        names = " or the ".join(nice(name) for name in missing or [goal.subject])
        return Outcome("missing", f"I cannot see the {names}.")
    if model.already_there(layout, goal.subject, ARM_CLEARANCE):
        return Outcome("already_done", f"{goal} is already true, so I left it alone.")

    if not can_reach(robot, layout[goal.subject]):
        return Outcome("out_of_reach", f"I cannot reach the {nice(goal.subject)} block.")
    spots = [
        s
        for s in model.right_spots(layout, goal.subject, ARM_CLEARANCE)
        if distance(s, layout.get(BOWL, (9, 9))) > BOWL_RADIUS
        and is_free(s, layout, goal.subject, clearance=ARM_CLEARANCE)
    ]
    if not spots:
        return Outcome("blocked", f"There is no free space to put {goal}.")
    spot = next((s for s in spots if can_reach(robot, s)), None)
    if spot is None:
        return Outcome("out_of_reach", f"I cannot reach anywhere that would put {goal}.")

    _, reason = run_plan(robot, make_plan(goal, robot.info), TaskSkills(robot, spot, seen))
    miss = distance(read_layout(robot)[goal.subject], spot)  # the table decides, not the arm
    if miss <= COPIED:
        return Outcome("done", reason)
    return Outcome("arm_failed", reason or f"{nice(goal.subject)} ended {100 * miss:.0f} cm away")


def make_plan(goal: Goal, info: SceneInfo) -> Plan:
    """The validated plan for a goal: into the bowl, or onto the chosen spot."""
    place_name = BOWL if goal.kind == "in_bowl" else SPOT
    spot = ObjectInfo(SPOT, "spot", "none", "world", (), AT_RADIUS, 0.0, graspable=False)
    known = replace(info, objects={**info.objects, SPOT: spot})
    return validate_plan(pick_and_place(goal.subject, target=place_name), known)


# --------------------------------------------------------------------------- #
# Copying a table, move after move, without starting over
# --------------------------------------------------------------------------- #


def put(robot: Robot, subject: str, spot: Spot) -> Outcome:
    """Move one block to a spot, from wherever the arm and the blocks are now."""
    now = read_layout(robot)
    into_bowl = distance(spot, now[BOWL]) <= BOWL_RADIUS
    goal = Goal("in_bowl", subject) if into_bowl else Goal("at_position", subject, spot=spot)
    if not can_reach(robot, now[subject]):
        return Outcome("out_of_reach", f"I cannot reach the {nice(subject)} block.")
    if not into_bowl and not is_free(spot, now, subject, clearance=ARM_CLEARANCE):
        return Outcome("blocked", f"There is no room for my fingers to put {nice(subject)} there.")
    if not can_reach(robot, spot):
        return Outcome("out_of_reach", f"I cannot reach the place where {nice(subject)} goes.")
    steps_ok, reason = run_plan(robot, make_plan(goal, robot.info), TaskSkills(robot, spot))
    robot.go_home()  # out of the way, and the same start for every move
    after = read_layout(robot)  # the table decides, not the arm
    miss = distance(after[subject], spot)
    if satisfied(goal, after) if into_bowl else miss <= COPIED:
        return Outcome("done", reason)
    return Outcome("arm_failed", reason or f"{nice(subject)} ended {100 * miss:.0f} cm away")


def match_table(robot: Robot, table: Layout, moved: Collection[str]) -> dict[str, Outcome]:
    """Make the arm's table look like ``table``. Blocks that are right already stay put.

    ``moved`` are the blocks that somebody just moved. Others are only touched if they are
    not where they should be, for example because an earlier try failed.
    """
    if BOWL in table and distance(table[BOWL], read_layout(robot)[BOWL]) > AT_RADIUS:
        robot.model.body(BOWL).pos[:2] = table[BOWL]  # it is part of the scene, not a block
        mujoco.mj_forward(robot.model, robot.data)
    now = read_layout(robot)
    blocks = [name for name in robot.info.cubes if name in table]
    todo = [n for n in blocks if n in moved or distance(now[n], table[n]) > AT_RADIUS]
    outcomes: dict[str, Outcome] = {}
    parked: set[str] = set()
    while todo:
        now = read_layout(robot)

        def in_the_way(name: str, now: Layout = now) -> list[str]:
            return [
                other
                for other in robot.info.cubes
                if other != name and distance(now[other], table[name]) < ARM_CLEARANCE
            ]

        # First those whose place is free, or will not become free by waiting.
        ready = [n for n in todo if not set(in_the_way(n)) & set(todo)]
        if ready:
            outcomes[ready[0]] = put(robot, ready[0], table[ready[0]])
            todo.remove(ready[0])
            continue
        # They wait for each other, like two blocks that swap places. Put one aside.
        waiting = in_the_way(todo[0])
        aside = next(n for n in waiting if n in todo)
        spot = _parking_spot(robot, aside, now, table) if aside not in parked else None
        parked.add(aside)
        if spot is None or not put(robot, aside, spot).ok:
            outcomes[todo[0]] = Outcome("blocked", f"The {nice(aside)} block is in the way.")
            todo.remove(todo[0])
    return outcomes


def _parking_spot(robot: Robot, name: str, now: Layout, table: Layout) -> Spot | None:
    """A free place nearby that nothing else needs."""
    places = [spot for other, spot in table.items() if other != BOWL]
    for spot in sorted(grid(), key=lambda s: distance(s, now[name])):
        clear = all(distance(spot, place) >= ARM_CLEARANCE for place in places)
        outside = distance(spot, now[BOWL]) > BOWL_RADIUS
        if clear and outside and is_free(spot, now, name, ARM_CLEARANCE) and can_reach(robot, spot):
            return spot
    return None
