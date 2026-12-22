"""Phase 5 gate: the EXPERIMENT is correct. Nothing here requires our method to win."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import taskmaster
from taskmaster import evaluate
from taskmaster.ask import Dialogue
from taskmaster.evaluate import METHODS, SimulatedUser, what_happened
from taskmaster.goals import KINDS, Goal, satisfied
from taskmaster.infer import Demonstration, infer

SOURCE = Path(taskmaster.__file__).parent
ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    evaluate.run_methods(seeds=2, out=out)
    return out


@pytest.fixture(scope="module")
def records(folder):
    return evaluate.read_log("methods", folder)


# --- gate: the hidden goal cannot leak ------------------------------------------- #

REPLAY = """
import json, sys
from taskmaster.ask import Dialogue
from taskmaster.infer import Demonstration, infer

# The simulated person does not even exist in this process.
assert "taskmaster.evaluate" not in sys.modules

for line in sys.stdin:
    case = json.loads(line)
    demos = [Demonstration(d["before"], d["after"]) for d in case["demonstrations"]]
    dialogue = Dialogue(infer(demos), case["policy"])
    for answer in case["answers"]:
        assert dialogue.decide().status == "ask"
        dialogue.answer(answer)
    decision = dialogue.decide()
    assert decision.status != "ask"
    print(json.dumps(decision.goal.to_dict() if decision.goal else None))
"""


def test_gate_decisions_follow_from_demonstrations_and_answers_alone(records):
    """The strongest check: a separate program, given only what a learner may know,
    must reach exactly the same decisions. If the hidden goal had leaked into the
    experiment in any way, the two would disagree."""
    cases, expected = [], []
    for record in records:
        for result in record["results"]:
            understand, policy = METHODS[result["method"]]
            if understand is not infer:
                continue
            shown = record["demonstrations"][: result["demos"]]
            cases.append({"demonstrations": shown, "policy": policy, "answers": result["answers"]})
            expected.append(result["chosen"])
    assert len(cases) == len(records) * 5 * 3
    done = subprocess.run(
        [sys.executable, "-c", REPLAY],
        input="\n".join(json.dumps(c) for c in cases),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert [json.loads(line) for line in done.stdout.splitlines()] == expected


def test_gate_nothing_a_learner_holds_leads_to_the_person_or_their_goal():
    rng = np.random.default_rng(1)
    secret = Goal("near", "red_cube", "blue_cube")
    person = SimulatedUser(secret, rng, noise=evaluate.NOISE)
    demos = [person.demonstrate()]
    dialogue = evaluate.start_learning("always ask", demos)
    while (decision := dialogue.decide()).status == "ask":
        for thing in reachable([dialogue, demos]):
            assert thing is not person and thing is not secret
        reply = person.answer(decision.question)
        assert type(reply) in (int, str)  # an answer is a plain choice, not an object
        dialogue.answer(reply)


def reachable(start):
    """Every object you can get to by following attributes and containers."""
    found, queue = {}, list(start)
    while queue:
        thing = queue.pop()
        if id(thing) in found:
            continue
        found[id(thing)] = thing
        if isinstance(thing, dict):
            queue += [*thing.keys(), *thing.values()]
        elif isinstance(thing, (list, tuple, set, frozenset)):
            queue += list(thing)
        elif hasattr(thing, "__dict__") and not isinstance(thing, type):
            queue += list(vars(thing).values())
    return list(found.values())


def test_the_reachable_check_would_catch_a_leak():
    """A test that cannot fail proves nothing, so leak on purpose and look."""
    person = SimulatedUser(Goal("in_bowl", "red_cube"), np.random.default_rng(0))
    demo = person.demonstrate()
    leaky = Dialogue(infer([demo]))
    leaky.friend = person
    assert any(thing is person for thing in reachable([leaky]))


@pytest.mark.parametrize("module", ["goals", "infer", "ask"])
def test_learner_code_never_imports_the_experiment(module):
    tree = ast.parse((SOURCE / f"{module}.py").read_text())
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any("evaluate" in name or "synthetic" in name for name in imported)


# --- gate: same seed, same result --------------------------------------------------- #


def test_gate_same_seed_gives_the_same_result(folder, tmp_path):
    evaluate.run_methods(seeds=1, out=tmp_path)
    again = (tmp_path / "methods" / "runs.jsonl").read_text()
    first = (folder / "methods" / "runs.jsonl").read_text()
    assert first.startswith(again)  # seed 0 of the longer run, byte for byte


# --- gate: one command rebuilds every table and chart from the logs ------------------- #


def test_gate_report_is_rebuilt_from_the_logs(tmp_path):
    """The committed logs must give exactly the committed tables, chart and README."""
    for name in evaluate.EXPERIMENTS:
        (tmp_path / name).mkdir()
        log = (ROOT / "results" / name / "runs.jsonl").read_text()
        (tmp_path / name / "runs.jsonl").write_text(log)
    report = evaluate.write_report(tmp_path).read_text()
    assert report == (ROOT / "results" / "REPORT.md").read_text()
    assert (tmp_path / "methods.png").stat().st_size > 10_000
    assert evaluate.readme_results(tmp_path) in (ROOT / "README.md").read_text()


def test_report_reads_the_log_and_not_a_memory(folder, tmp_path):
    """Change one logged run and the table must change with it."""
    records = evaluate.read_log("methods", folder)
    for result in records[0]["results"]:
        result["right_goal"] = not result["right_goal"]
    evaluate.write_log("methods", records, tmp_path)
    assert evaluate.methods_report(tmp_path) != evaluate.methods_report(folder)


# --- the comparison is fair ------------------------------------------------------------ #


def test_every_person_is_tried_with_every_method_and_count(records):
    assert {r["kind"] for r in records} == set(KINDS)
    for record in records:
        tried = [(r["method"], r["demos"]) for r in record["results"]]
        assert sorted(tried) == sorted((m, n) for m in METHODS for n in range(1, 6))


def test_the_test_table_is_new_and_leaves_work_to_do(records):
    for record in records:
        shown = [d[when] for d in record["demonstrations"] for when in ("before", "after")]
        assert record["table"] not in shown
        assert not satisfied(Goal.from_dict(record["wanted"]), record["table"])


def test_only_the_asking_methods_ask(records):
    for result in evaluate.flatten(records):
        if result["method"] in ("copy position", "best guess"):
            assert result["answers"] == []
        if result["method"] == "always ask":
            assert len(result["answers"]) >= 1


def test_copying_uses_the_last_final_position():
    layout = {"red_cube": (0.4, 0.0), "blue_cube": (0.5, 0.1)}
    demos = [
        Demonstration(layout, {**layout, "red_cube": (0.45, -0.1)}),
        Demonstration(layout, {**layout, "red_cube": (0.55, -0.2)}),
    ]
    assert evaluate.copy_final_position(demos).goals[0].spot == (0.55, -0.2)
    assert evaluate.copy_final_position([Demonstration(layout, layout)]).goals == []


@pytest.mark.parametrize(
    "chosen, right, success, bin_",
    [
        ({}, True, True, "success"),
        ({}, True, False, "right goal, arm failed"),
        ({}, False, False, "wrong goal"),
        ({}, False, True, "wrong goal, lucky"),
        (None, False, False, "no goal"),
    ],
)
def test_wrong_goals_are_counted_apart_from_arm_failures(chosen, right, success, bin_):
    assert what_happened({"chosen": chosen, "right_goal": right, "success": success}) == bin_
