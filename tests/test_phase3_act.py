"""Phase 3 gate: demonstration -> question -> arm, plus every awkward case."""

import numpy as np
import pytest

from taskmaster import act, evaluate
from taskmaster.act import achieve, read_layout, set_layout
from taskmaster.ask import Decision, Dialogue
from taskmaster.goals import AT_RADIUS, KINDS, Goal, distance, satisfied
from taskmaster.infer import infer

TABLE = {
    "red_cube": (0.40, -0.20),
    "green_cube": (0.55, -0.20),
    "blue_cube": (0.48, 0.00),
    "bowl": (0.48, 0.25),
}


def clear(kind: str, reference: str | None = None, spot=None) -> Decision:
    return Decision("clear", goal=Goal(kind, "red_cube", reference, spot))


@pytest.fixture
def robot():
    robot = evaluate.shared_robot()
    set_layout(robot, TABLE)
    return robot


def arm_state(robot):
    """Simulated time and joint angles: if neither changed, nothing moved."""
    return float(robot.data.time), robot.data.qpos.copy().tolist()


# --- gate: the whole loop, 20 unseen tables per goal type ---------------------- #


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    return evaluate.run_acting(seeds=20, out=tmp_path_factory.mktemp("results"))


@pytest.mark.parametrize("kind", KINDS)
def test_gate_full_loop_succeeds_for(kind, records):
    group = [r for r in records if r["kind"] == kind]
    assert len(group) == 20
    assert sum(r["success"] for r in group) >= 16  # 80%


def test_gate_the_loop_really_includes_questions(records):
    assert sum(r["questions"] for r in records) > 0


def test_same_seed_gives_the_same_run(records):
    """Also proves a trial does not depend on what the robot did before it."""
    for index in (3, 77, 139):
        old = records[index]
        assert evaluate.acting_trial((old["kind"], old["seed"])) == old


# --- gate: nothing moves until the goal is clear -------------------------------- #


def test_gate_arm_stays_still_while_a_question_is_open(robot):
    before = {**TABLE}
    after = {**TABLE, "red_cube": (0.48, 0.10)}
    decision = Dialogue(infer([evaluate.Demonstration(before, after)])).decide()
    assert decision.status == "ask"
    start = arm_state(robot)
    assert achieve(robot, decision).status == "not_clear"
    assert achieve(robot, Decision("stuck", reason="show me again")).status == "not_clear"
    assert arm_state(robot) == start


# --- gate: awkward goals are explained, not crashed on --------------------------- #


def test_gate_already_satisfied_is_left_alone(robot):
    start = arm_state(robot)
    assert achieve(robot, clear("right_of", "blue_cube")).status == "already_done"
    assert arm_state(robot) == start


def test_gate_blocked_spot(robot):
    start = arm_state(robot)
    outcome = achieve(robot, clear("at_position", spot=TABLE["green_cube"]))
    assert outcome.status == "blocked" and "no free space" in outcome.reason
    assert arm_state(robot) == start


def test_gate_out_of_reach_spot(robot):
    start = arm_state(robot)
    assert achieve(robot, clear("at_position", spot=(1.20, 0.0))).status == "out_of_reach"
    assert arm_state(robot) == start


def test_gate_out_of_reach_block(robot):
    seen = {**TABLE, "red_cube": (0.95, 0.0)}
    outcome = achieve(robot, clear("in_bowl"), seen)
    assert outcome.status == "out_of_reach" and "red" in outcome.reason


def test_missing_block_is_reported(robot):
    seen = {k: v for k, v in TABLE.items() if k != "blue_cube"}
    outcome = achieve(robot, clear("left_of", "blue_cube"), seen)
    assert outcome.status == "missing" and "blue" in outcome.reason


def test_a_crowded_side_uses_another_free_spot(robot):
    """The Phase 0 failure: the usual drop spot is taken, but others are fine."""
    crowded = {**TABLE, "green_cube": (0.48, 0.12), "bowl": (0.48, 0.28)}
    set_layout(robot, crowded)
    goal = clear("left_of", "blue_cube")
    assert achieve(robot, goal).status == "done"
    end = read_layout(robot)
    assert satisfied(goal.goal, end)
    assert distance(end["green_cube"], crowded["green_cube"]) < 0.005  # left undisturbed


def test_a_block_can_be_taken_out_of_the_bowl(robot):
    set_layout(robot, {**TABLE, "red_cube": TABLE["bowl"]})
    assert achieve(robot, clear("right_of", "blue_cube")).status == "done"


# --- placing at an exact position ------------------------------------------------ #


def test_exact_placement_is_accurate(robot):
    rng = np.random.default_rng(0)
    for _ in range(8):
        goal = evaluate.random_goal("at_position", rng)
        set_layout(robot, evaluate.fresh_table(goal, rng))
        assert achieve(robot, Decision("clear", goal=goal)).status == "done"
        error = distance(read_layout(robot)[goal.subject], goal.spot)
        assert error < AT_RADIUS / 2


def test_the_arm_trusts_what_it_saw_not_the_truth(robot):
    """If the camera is 5 cm wrong the grasp must really miss."""
    x, y = TABLE["red_cube"]
    outcome = achieve(robot, clear("in_bowl"), {**TABLE, "red_cube": (x, y + 0.05)})
    assert outcome.status == "arm_failed"
    # A few millimetres is fine.
    set_layout(robot, TABLE)
    assert achieve(robot, clear("in_bowl"), {**TABLE, "red_cube": (x + 0.004, y - 0.004)}).ok


def test_plans_go_through_lang2acts_validator(robot):
    from lang2act.planner import PlanError

    plan = act.make_plan(Goal("in_bowl", "red_cube"), robot.info)
    assert [s.skill for s in plan.steps] == ["move_to", "grasp", "lift", "place", "release"]
    with pytest.raises(PlanError):
        act.make_plan(Goal("in_bowl", "pink_cube"), robot.info)
