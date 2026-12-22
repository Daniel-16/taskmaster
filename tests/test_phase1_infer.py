"""Phase 1 gate: demonstrations -> goals, with no camera and no arm."""

import numpy as np
import pytest

from taskmaster.evaluate import BLOCKS, demonstrate, random_goal
from taskmaster.goals import KINDS, Goal, mirrored, same_goal, satisfied
from taskmaster.infer import Demonstration, infer

BOWL_AT = (0.48, 0.25)


def demo(before: dict, **after) -> Demonstration:
    """A demonstration where only the named blocks move."""
    start = {f"{k}_cube": v for k, v in before.items()} | {"bowl": BOWL_AT}
    return Demonstration(start, start | {f"{k}_cube": v for k, v in after.items()})


def contains(goals: list[Goal], wanted: Goal) -> bool:
    return any(same_goal(g, wanted) for g in goals)


# --- goal definitions -------------------------------------------------------- #


def test_directions_use_the_robots_frame():
    layout = {"red_cube": (0.45, 0.10), "blue_cube": (0.45, 0.0), "green_cube": (0.60, 0.0)}
    assert satisfied(Goal("left_of", "red_cube", "blue_cube"), layout)  # +y is left
    assert satisfied(Goal("behind", "green_cube", "blue_cube"), layout)  # +x is away
    assert not satisfied(Goal("right_of", "red_cube", "blue_cube"), layout)


@pytest.mark.parametrize("kind", ["left_of", "right_of", "behind", "in_front_of", "near"])
def test_mirrored_goals_agree_on_every_table(kind):
    rng = np.random.default_rng(0)
    goal = Goal(kind, "red_cube", "blue_cube")
    for _ in range(200):
        layout = {n: tuple(rng.uniform(0.3, 0.6, 2)) for n in BLOCKS}
        assert satisfied(goal, layout) == satisfied(mirrored(goal), layout)


def test_malformed_goals_are_refused():
    for bad in [("left_of", "red_cube", None), ("in_bowl", "red_cube", "blue_cube")]:
        with pytest.raises(ValueError):
            Goal(*bad)
    with pytest.raises(ValueError):
        Goal("at_position", "red_cube")


# --- gate: every goal type is recovered from clean demonstrations ------------- #

HAND_WRITTEN = {
    # Red ends up on the named side of blue in both, but nowhere near the same place.
    "left_of": [
        demo(
            {"red": (0.40, -0.30), "blue": (0.45, -0.05), "green": (0.58, -0.25)}, red=(0.46, 0.12)
        ),
        demo(
            {"red": (0.60, -0.31), "blue": (0.55, -0.20), "green": (0.38, 0.00)}, red=(0.54, -0.07)
        ),
    ],
    "right_of": [
        demo({"red": (0.40, 0.10), "blue": (0.45, 0.00), "green": (0.60, 0.05)}, red=(0.46, -0.18)),
        demo(
            {"red": (0.60, 0.00), "blue": (0.55, -0.15), "green": (0.38, -0.31)}, red=(0.54, -0.31)
        ),
    ],
    "behind": [
        demo(
            {"red": (0.36, 0.10), "blue": (0.40, -0.10), "green": (0.50, -0.30)}, red=(0.59, -0.08)
        ),
        demo(
            {"red": (0.40, -0.10), "blue": (0.45, 0.05), "green": (0.61, -0.05)}, red=(0.60, 0.07)
        ),
    ],
    "in_front_of": [
        demo(
            {"red": (0.60, 0.10), "blue": (0.58, -0.10), "green": (0.45, -0.30)}, red=(0.40, -0.12)
        ),
        demo(
            {"red": (0.55, -0.20), "blue": (0.52, 0.05), "green": (0.36, -0.10)}, red=(0.36, 0.03)
        ),
    ],
    # Close to blue, on a different side each time.
    "near": [
        demo(
            {"red": (0.36, 0.10), "blue": (0.55, -0.10), "green": (0.40, -0.28)}, red=(0.55, -0.19)
        ),
        demo({"red": (0.60, -0.30), "blue": (0.45, 0.00), "green": (0.58, 0.05)}, red=(0.36, 0.00)),
    ],
    "in_bowl": [
        demo(
            {"red": (0.40, -0.30), "blue": (0.45, -0.05), "green": (0.58, -0.25)}, red=(0.48, 0.25)
        ),
        demo({"red": (0.40, 0.00), "blue": (0.60, 0.10), "green": (0.55, -0.20)}, red=(0.50, 0.27)),
    ],
    # The same spot, while everything around it changes.
    "at_position": [
        demo(
            {"red": (0.40, -0.30), "blue": (0.45, 0.10), "green": (0.58, -0.25)}, red=(0.50, -0.05)
        ),
        demo(
            {"red": (0.60, 0.10), "blue": (0.45, -0.20), "green": (0.58, 0.02)}, red=(0.505, -0.05)
        ),
    ],
}


@pytest.mark.parametrize("kind", KINDS)
def test_gate_every_goal_type_is_recovered(kind):
    best = infer(HAND_WRITTEN[kind]).ranked[0].goal
    assert best.kind == kind
    assert best.subject == "red_cube"
    assert best.reference in (None, "blue_cube")


@pytest.mark.parametrize("kind", KINDS)
def test_true_goal_always_survives_and_usually_wins(kind):
    """The same on random tables, so the examples above cannot be lucky picks."""
    wins = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        goal = random_goal(kind, rng)
        found = infer([demonstrate(goal, rng) for _ in range(5)])
        assert contains(found.goals, goal), f"seed {seed}: lost {goal}"
        wins += same_goal(found.goals[0], goal)
    assert wins >= 27, f"{kind}: right goal ranked first in only {wins}/30"


# --- gate: ambiguity ----------------------------------------------------------- #

BESIDE_BLUE = demo(
    {"red": (0.40, -0.30), "blue": (0.45, -0.05), "green": (0.58, -0.25)}, red=(0.45, 0.04)
)


def test_gate_ambiguous_demonstration_returns_several_goals():
    found = infer([BESIDE_BLUE])
    assert contains(found.goals, Goal("left_of", "red_cube", "blue_cube"))
    assert contains(found.goals, Goal("near", "red_cube", "blue_cube"))
    assert contains(found.goals, Goal("at_position", "red_cube", spot=(0.45, 0.04)))
    assert sum(r.probability for r in found.ranked) == pytest.approx(1)


def test_gate_second_demonstration_removes_a_wrong_goal():
    near, left = (Goal(k, "red_cube", "blue_cube") for k in ("near", "left_of"))
    far_left = demo(
        {"red": (0.60, -0.31), "blue": (0.45, -0.25), "green": (0.40, 0.10)}, red=(0.46, -0.05)
    )
    assert contains(infer([BESIDE_BLUE]).goals, near)
    after_two = infer([BESIDE_BLUE, far_left]).goals
    assert contains(after_two, left)
    assert not contains(after_two, near)


# --- gate: noise --------------------------------------------------------------- #


@pytest.mark.parametrize("kind", KINDS)
def test_gate_small_noise_does_not_remove_the_true_goal(kind):
    """5 mm of camera error on every coordinate, 3 demonstrations, 60 tables."""
    kept = 0
    for seed in range(60):
        rng = np.random.default_rng(1000 + seed)
        goal = random_goal(kind, rng)
        demos = [demonstrate(goal, rng, noise=0.005) for _ in range(3)]
        kept += contains(infer(demos).goals, goal)
    assert kept == 60, f"{kind}: true goal survived only {kept}/60"


# --- gate: nothing moved ------------------------------------------------------- #


def test_gate_nothing_moved_is_handled_clearly():
    still = demo({"red": (0.40, -0.30), "blue": (0.45, -0.05)}, red=(0.405, -0.298))
    alone = infer([still])
    assert alone.goals == []
    assert "nothing moved" in alone.notes[0]
    # A wasted demonstration must not spoil a good one.
    mixed = infer([BESIDE_BLUE, still])
    assert mixed.ranked == infer([BESIDE_BLUE]).ranked
    assert "Demonstration 2: nothing moved" in mixed.notes[0]


def test_no_demonstrations_gives_no_goals():
    assert infer([]).goals == []


def test_contradictory_demonstrations_say_so():
    red = demo({"red": (0.40, -0.30), "blue": (0.45, -0.05)}, red=(0.45, 0.10))
    blue = demo({"red": (0.40, -0.30), "blue": (0.45, -0.05)}, blue=(0.60, 0.05))
    found = infer([red, blue])
    assert found.goals == []
    assert "No single goal" in found.notes[-1]


def test_missing_block_is_reported_not_a_crash():
    before = {"red_cube": (0.40, -0.30), "blue_cube": (0.45, -0.05), "bowl": BOWL_AT}
    after = {"red_cube": (0.45, 0.10), "bowl": BOWL_AT}
    found = infer([Demonstration(before, after)])
    assert "blue" in found.notes[0]
    assert all(g.reference != "blue_cube" for g in found.goals)


def test_either_block_may_be_the_one_that_moves():
    """Red-left-of-blue shown by moving red, then by moving blue, is one goal."""
    moves_red = HAND_WRITTEN["left_of"][0]
    moves_blue = demo(
        {"red": (0.50, 0.05), "blue": (0.40, 0.10), "green": (0.38, -0.30)}, blue=(0.52, -0.20)
    )
    goals = infer([moves_red, moves_blue]).goals
    assert same_goal(goals[0], Goal("left_of", "red_cube", "blue_cube"))


def test_more_evidence_does_not_favour_the_wrong_goal():
    """Regression: "at this spot" used to win too easily when two landings were
    merely in the same region, so a third in_bowl demonstration made things worse."""
    right = {1: 0, 3: 0}
    for seed in range(150):
        rng = np.random.default_rng(7000 + seed)
        goal = random_goal("in_bowl", rng)
        demos = [demonstrate(goal, rng, noise=0.005) for _ in range(3)]
        for n in right:
            right[n] += same_goal(infer(demos[:n]).goals[0], goal)
    assert right[3] >= right[1] - 5  # 5 of 150 is just chance
