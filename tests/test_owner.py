"""ML3 gate: the model learns a line from moves that a real person recorded."""

import json
from pathlib import Path

import pytest
from test_arrange import moves

from taskmaster import evaluate, shapes
from taskmaster.show import DemoFile, demonstrations, read_demos

ROOT = Path(__file__).parent.parent


def recorded(folder, train=12, test=4):
    path = folder / "demos.jsonl"
    file, shown = DemoFile(path), moves("line", train + test)
    for i, demo in enumerate(shown):
        file.add("line", "train" if i < train else "test", demo)
    return path


# --- the gate, on the committed log ------------------------------------------------------ #


def line_record():
    first = evaluate.read_log("owner", ROOT / "results")[0]
    assert (first["shape"], first["draw"]) == ("line", 0)
    return first


def test_gate_ten_real_moves_of_a_line_are_enough():
    (row,) = [
        r
        for r in line_record()["results"]
        if r["learner"] == "our model" and r["moves"] == shapes.GATE_MOVES == 10
    ]
    assert len(row["off_by_mm"]) >= 10
    assert sum(mm <= 20 for mm in row["off_by_mm"]) / len(row["off_by_mm"]) >= 0.9


def test_gate_the_log_belongs_to_the_recorded_moves_and_leaves_none_out():
    demos = read_demos(ROOT / "results" / "arrangements" / "demos.jsonl")
    shown, tests = (demonstrations(demos, "line", use) for use in ("train", "test"))
    first = line_record()
    assert (first["training_moves"], first["test_moves"]) == (len(shown), len(tests))
    ours = shapes.our_model(shown[:10])
    row = next(r for r in first["results"] if (r["learner"], r["moves"]) == ("our model", 10))
    assert row["times_chance"] == pytest.approx(
        [shapes.times_chance(ours, d) for d in tests], rel=0.01
    )


def test_test_moves_come_from_another_session():
    demos = read_demos(ROOT / "results" / "arrangements" / "demos.jsonl")
    sessions = {use: {d["session"] for d in demos if d["use"] == use} for use in ("train", "test")}
    assert sessions["test"] and not sessions["train"] & sessions["test"]


# --- the experiment ----------------------------------------------------------------------- #


def test_the_experiment_is_repeatable_and_treats_all_learners_alike(tmp_path):
    path = recorded(tmp_path)
    first = evaluate.run_owner(1, tmp_path / "a", path)
    assert first == evaluate.run_owner(1, tmp_path / "b", path)
    assert [r["draw"] for r in first] == [0, 1]
    for record in first:
        tried = [(r["learner"], r["moves"]) for r in record["results"]]
        assert sorted(tried) == sorted((m, n) for m in shapes.LEARNERS for n in shapes.REAL_COUNTS)
        assert all(len(r["off_by_mm"]) == 4 for r in record["results"])


def test_the_test_moves_cannot_change_what_is_learned(tmp_path):
    """The same training moves, tested on other moves: the shared test move scores alike."""
    shown, tests = moves("line", 5), moves("line", 3, seed=900)
    one = shapes.real_trial(("line", 0, shown, tests))["results"]
    two = shapes.real_trial(("line", 0, shown, tests[:1]))["results"]
    assert [r["off_by_mm"][0] for r in one] == [r["off_by_mm"][0] for r in two]


def test_with_few_moves_the_larger_counts_are_left_out(tmp_path):
    evaluate.run_owner(1, tmp_path, recorded(tmp_path, train=3, test=2))
    report = evaluate.owner_report(tmp_path)
    assert "3 moves to train on, 2 to test" in report
    assert "with 10 moves" not in report


def test_without_test_moves_there_is_no_result(tmp_path):
    assert evaluate.run_owner(1, tmp_path, recorded(tmp_path, train=2, test=0)) == []
    report = evaluate.owner_report(tmp_path)
    assert "yet" in report and "|" not in report


def test_the_report_counts_what_is_in_the_log(tmp_path):
    row = {"learner": "our model", "moves": 10, "off_by_mm": [1.0, 20.0, 20.1, 90.0]}
    log = {"shape": "line", "draw": 0, "training_moves": 10, "test_moves": 4, "results": [row]}
    evaluate.write_log("owner", [json.loads(json.dumps(log))], tmp_path)
    assert "Our model with 10 moves: 2/4 = 50.0%" in evaluate.owner_report(tmp_path)
