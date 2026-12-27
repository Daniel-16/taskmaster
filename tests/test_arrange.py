"""ML2 gate: the model learns an arrangement from a few moves of a simulated teacher."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from taskmaster import cli, evaluate, shapes
from taskmaster.act import ARM_CLEARANCE
from taskmaster.arrange import (
    FEATURES,
    Arrangement,
    Choice,
    describe,
    free_spots,
    load_models,
    save_models,
    train,
)
from taskmaster.goals import distance
from taskmaster.infer import Demonstration
from taskmaster.shapes import MOVER, SHAPES, new_table, off_by, seen_by_camera, show_once
from taskmaster.show import DemoFile

SOURCE = Path(cli.__file__).parent
ROOT = Path(__file__).parent.parent
#: Not the seeds of the logged experiment, and not those used to choose the settings.
SEED = 500


def moves(shape, count, seed=SEED):
    rng = np.random.default_rng([seed, SHAPES.index(shape)])
    return [show_once(shape, rng) for _ in range(count)]


def share_right(shape, seeds, count, tables=20):
    right = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 1])
        model = train(moves(shape, count, seed))
        for _ in range(tables):
            table = new_table(shape, rng)
            best = model.best_spots(seen_by_camera(table, rng), MOVER, ARM_CLEARANCE)[0]
            a, b = table["green_cube"], table["blue_cube"]
            right.append(off_by(shape, np.array([best]), a, b)[0] <= 0.02)
    return np.mean(right)


# --- the gate --------------------------------------------------------------------------- #


def test_gate_five_moves_are_enough_for_a_line():
    assert share_right("line", range(SEED, SEED + 5), count=5) >= 0.9


def test_gate_training_twice_gives_the_same_weights():
    assert train(moves("line", 5)) == train(moves("line", 5))


def test_gate_the_logged_experiment_agrees():
    """The same limit, on the committed log that the report is made from."""
    rows = [
        result
        for record in evaluate.read_log("learning", ROOT / "results")
        if record["shape"] == "line"
        for result in record["results"]
        if result["learner"] == "our model" and result["moves"] == 5
    ]
    assert len(rows) >= 10
    assert np.mean([mm <= 20 for row in rows for mm in row["off_by_mm"]]) >= 0.9


# --- it learns, and only from the moves --------------------------------------------------- #


def test_different_moves_teach_different_arrangements():
    """The code is the same for every shape. Only the moves differ."""
    line, corner = train(moves("line", 10)), train(moves("corner", 10))
    for shape, right, wrong in (("line", line, corner), ("corner", corner, line)):
        unseen = moves(shape, 20, seed=SEED + 50)
        better = [right.times_chance(d) > wrong.times_chance(d) for d in unseen]
        assert np.mean(better) > 0.8


@pytest.mark.parametrize("shape", ["line", "middle", "corner"])
def test_moves_it_has_not_seen_are_more_probable_than_by_chance(shape):
    model = train(moves(shape, 10))
    unseen = moves(shape, 30, seed=SEED + 60)
    assert np.mean([np.log(model.times_chance(d)) for d in unseen]) > 0


def test_the_learner_never_imports_the_teacher():
    for module in ("arrange", "show"):
        tree = ast.parse((SOURCE / f"{module}.py").read_text())
        froms = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        plain = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any("shapes" in m or "evaluate" in m for m in froms | plain)


# --- the parts ------------------------------------------------------------------------------ #


A, B = (0.45, -0.10), (0.51, 0.06)


def test_the_two_others_can_be_swapped():
    spots = free_spots(A, B)
    assert np.allclose(describe(spots, A, B), describe(spots, B, A))


def test_every_feature_has_a_name_and_a_sensible_size():
    table = describe(free_spots(A, B), A, B)
    assert table.shape[1] == len(FEATURES)
    assert np.isfinite(table).all() and np.abs(table).max() < 20


def test_the_slope_used_in_training_is_right(monkeypatch):
    """Compare it with simply trying slightly different weights."""
    from scipy.optimize import check_grad

    from taskmaster import arrange

    caught = {}

    def look_inside(function, start, **rest):
        caught["function"] = function
        raise InterruptedError

    monkeypatch.setattr(arrange, "minimize", look_inside)
    with pytest.raises(InterruptedError):
        train(moves("line", 3))
    function = caught["function"]
    weights = np.random.default_rng(0).normal(0, 1, len(FEATURES))
    error = check_grad(lambda w: function(w)[0], lambda w: function(w)[1], weights)
    assert error < 1e-3 * np.linalg.norm(function(weights)[1])


def test_without_weights_every_spot_is_equally_likely():
    blank = Arrangement((0.0,) * len(FEATURES), 0)
    assert blank.times_chance(moves("line", 1)[0]) == pytest.approx(1.0)


def test_the_arm_only_gets_spots_with_room_for_its_fingers():
    layout = {"red": (0.40, 0.2), "green": A, "blue": B, "bowl": (0.0, 0.42)}
    best = train(moves("middle", 3)).best_spots(layout, "red", ARM_CLEARANCE)
    assert all(distance(spot, other) >= ARM_CLEARANCE for spot in best for other in (A, B))


def test_moves_it_cannot_use_are_refused_with_a_reason():
    with pytest.raises(ValueError, match="no moves"):
        train([])
    before = {"red": (0.4, 0.2), "green": A, "blue": B}
    with pytest.raises(ValueError, match="exactly one thing"):
        Choice.of(Demonstration(before, before))
    two = {"red": (0.4, 0.2), "green": A}
    with pytest.raises(ValueError, match="three things"):
        Choice.of(Demonstration(two, {**two, "red": (0.5, 0.2)}))


def test_the_ruler_measures_known_tables():
    a, b = (0.40, 0.0), (0.40, 0.20)
    cases = {
        "line": [((0.40, 0.10), 0.0), ((0.43, 0.10), 0.03), ((0.40, -0.10), 0.0)],
        "middle": [((0.40, 0.10), 0.0), ((0.43, 0.14), 0.05)],
        "corner": [((0.55, 0.0), 0.0), ((0.55, 0.21), 0.01)],
        "triangle": [((0.40 + 0.2 * np.sqrt(3) / 2, 0.10), 0.0)],
    }
    for shape, points in cases.items():
        for spot, expected in points:
            assert off_by(shape, np.array([spot]), a, b)[0] == pytest.approx(expected, abs=1e-9)


# --- the files and the commands --------------------------------------------------------------- #


def test_the_saved_model_is_readable_and_works_the_same(tmp_path):
    model, path = train(moves("line", 5)), tmp_path / "model.json"
    save_models({"line": model}, path)
    saved = json.loads(path.read_text())["line"]
    assert saved["moves"] == 5 and list(saved["weights"]) == list(FEATURES)
    again = load_models(path)["line"]
    demo = moves("line", 1, seed=SEED + 70)[0]
    assert again.times_chance(demo) == pytest.approx(model.times_chance(demo), rel=0.01)
    assert load_models(tmp_path / "nothing.json") == {}


def test_a_model_with_other_features_is_refused(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"line": {"moves": 1, "weights": {"colour": 1.0}}}))
    with pytest.raises(ValueError, match="taskmaster learn"):
        load_models(path)


def test_learn_uses_the_training_moves_and_never_the_test_moves(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["learn"]) == 1
    assert "taskmaster show line" in capsys.readouterr().out
    shown = moves("line", 6)
    file = DemoFile()
    for demo in shown[:4]:
        file.add("line", "train", demo)
    for demo in shown[4:]:
        file.add("line", "test", demo)
    file.add("corner", "test", moves("corner", 1)[0])
    assert cli.main(["learn"]) == 0
    assert "corner: only test moves" in capsys.readouterr().out
    models = load_models()
    assert set(models) == {"line"} and models["line"].moves == 4
    assert models["line"].weights == pytest.approx(train(shown[:4]).weights, abs=1e-3)


def test_the_experiment_is_repeatable_and_treats_all_learners_alike():
    first, again = (shapes.learning_trial(("line", SEED)) for _ in range(2))
    assert first == again
    tried = [(r["learner"], r["moves"]) for r in first["results"]]
    assert sorted(tried) == sorted((m, n) for m in shapes.LEARNERS for n in shapes.COUNTS)
    assert all(len(r["off_by_mm"]) == shapes.NEW_TABLES for r in first["results"])
