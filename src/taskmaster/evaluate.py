"""Experiments: run many trials, log every one, and build tables from the logs.

Rule for this file: a number is only ever printed from a log on disk. Each
experiment writes one JSON line per trial to ``results/<name>/runs.jsonl``, and
the tables are computed by reading that file back.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from lang2act.robot import Robot
from lang2act.scene import SceneConfig
from lang2act.skills import RELATIONS
from lang2act.stats import wilson

from . import act
from .goals import DIRECTIONS, Goal, distance, nice, satisfied

RESULTS = Path("results")
#: One process per physical-ish core, leaving one free so the laptop stays usable.
WORKERS = max(1, (os.cpu_count() or 2) - 1)

Record = dict[str, Any]


def run_parallel(job: Callable[[Any], Record], items: Iterable[Any]) -> list[Record]:
    """Run ``job`` over ``items`` on several cores. Results keep the input order."""
    # One maths thread per process. Otherwise every worker starts four of its own
    # and they spend their time fighting over the same cores.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["taskmaster.evaluate"])  # import once, not per worker
    with ProcessPoolExecutor(WORKERS, mp_context=context) as pool:
        return list(pool.map(job, items, chunksize=4))


def write_log(name: str, records: list[Record], out: Path = RESULTS) -> Path:
    path = out / name / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def read_log(name: str, out: Path = RESULTS) -> list[Record]:
    return [json.loads(line) for line in (out / name / "runs.jsonl").read_text().splitlines()]


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


# --------------------------------------------------------------------------- #
# Phase 0: can the arm do lang2act's four relations at all?
# --------------------------------------------------------------------------- #


def relation_trial(job: tuple[str, int]) -> Record:
    """One run of one relation, using lang2act unchanged and simulator positions."""
    relation, seed = job
    robot = Robot.from_config(SceneConfig(seed=seed))
    subject, reference = np.random.default_rng(seed).permutation(robot.info.cubes)[:2]
    goal = Goal(relation, str(subject), str(reference))
    start = act.read_layout(robot)

    steps = act.pick_and_place(goal.subject, relation=relation, reference=goal.reference)
    steps_ok, reason = act.run_plan(robot, act.validate_plan(steps, robot.info))
    end = act.read_layout(robot)

    # The arm saying "every step worked" is not enough: look at the table too.
    goal_met = satisfied(goal, end)
    if steps_ok and not goal_met:
        reason = "every step passed but the goal is not true at the end"
    if reason:
        reason += f" ({drop_spot_note(goal, start)})"
    return {
        "relation": relation,
        "seed": seed,
        "goal": goal.to_dict(),
        "success": steps_ok and goal_met,
        "reason": reason,
        "start": start,
        "end": end,
    }


def drop_spot_note(goal: Goal, start: act.Layout) -> str:
    """What lang2act's fixed 12 cm drop spot was closest to, to explain a failure."""
    (dx, dy), (x, y) = RELATIONS[goal.kind], start[str(goal.reference)]
    others = [name for name in start if name not in (goal.subject, goal.reference)]
    gaps = {name: distance((x + dx, y + dy), start[name]) for name in others}
    name = min(gaps, key=lambda n: gaps[n])
    return f"drop spot was {gaps[name] * 100:.1f} cm from the centre of the {nice(name)}"


def run_relations(seeds: int = 20, out: Path = RESULTS) -> list[Record]:
    jobs = [(relation, seed) for relation in DIRECTIONS for seed in range(seeds)]
    records = run_parallel(relation_trial, jobs)
    write_log("relations", records, out)
    return records


def relations_report(out: Path = RESULTS) -> str:
    records = read_log("relations", out)
    rows = []
    for relation in (*DIRECTIONS, "all"):
        group = [r for r in records if relation in (r["relation"], "all")]
        wins = sum(r["success"] for r in group)
        rows.append([relation, f"{wins}/{len(group)}", wilson(wins, len(group)).pct()])
    failures = [
        f"- seed {r['seed']}, {Goal.from_dict(r['goal'])}: {r['reason']}"
        for r in records
        if not r["success"]
    ]
    table = markdown_table(["relation", "success", "rate [95% Wilson interval]"], rows)
    return table + "\n\nFailures:\n" + ("\n".join(failures) or "- none")
