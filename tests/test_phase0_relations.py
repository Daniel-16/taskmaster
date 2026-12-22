"""Phase 0 gate: lang2act's four relations, 20 seeds each, at least 72 of 80."""

import pytest

from taskmaster import act, evaluate
from taskmaster.goals import DIRECTIONS


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    return evaluate.run_relations(seeds=20, out=tmp_path_factory.mktemp("results"))


def test_gate_at_least_72_of_80(records):
    assert len(records) == 80
    assert {r["relation"] for r in records} == set(DIRECTIONS)
    assert sum(r["success"] for r in records) >= 72


def test_every_failure_has_a_reason(records):
    assert all(r["success"] != bool(r["reason"]) for r in records)


def test_set_layout_puts_things_where_asked():
    from lang2act.robot import Robot
    from lang2act.scene import SceneConfig

    robot = Robot.from_config(SceneConfig(seed=0))
    wanted = {
        "red_cube": (0.40, -0.20),
        "green_cube": (0.50, 0.00),
        "blue_cube": (0.50, 0.25),
        "bowl": (0.50, 0.25),
    }
    act.set_layout(robot, wanted)
    for name, spot in act.read_layout(robot).items():
        assert spot == pytest.approx(wanted[name], abs=0.002)
