"""Experiments: run many trials, log every one, and build tables from the logs.

Rule for this file: a number is only ever printed from a log on disk. Each
experiment writes one JSON line per trial to ``results/<name>/runs.jsonl``, and
the tables are computed by reading that file back. The people in the experiments are
simulated. Lessons with real people come from ``taskmaster watch`` and are kept apart.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from lang2act.robot import Robot
from lang2act.scene import SceneConfig
from lang2act.skills import RELATIONS
from lang2act.stats import Interval, fmt_mean, mean_ci, wilson
from matplotlib.figure import Figure

from . import act
from .arrange import other_two
from .ask import Answer, Decision, Dialogue, Policy, Question, converse
from .goals import (
    BLOCK_SIZE,
    BOWL,
    BOWL_RADIUS,
    DIRECTIONS,
    KINDS,
    WORK_X,
    WORK_Y,
    Goal,
    Layout,
    Spot,
    distance,
    is_free,
    nice,
    same_goal,
    satisfied,
)
from .infer import Demonstration, Inference, RankedGoal, infer
from .observe import observe
from .shapes import (
    CLOSE_ENOUGH,
    COUNTS,
    GATE_MOVES,
    LEARNERS,
    NEW_TABLES,
    REAL_COUNTS,
    SHAPES,
    learning_trial,
    off_by,
    real_trial,
)
from .show import DEMOS, demonstrations, read_demos
from .synthetic import LIGHTS, random_view, render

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
    with ProcessPoolExecutor(WORKERS, context, cv2.setNumThreads, (1,)) as pool:
        return list(pool.map(job, items, chunksize=4))


def write_log(name: str, records: list[Record], out: Path = RESULTS) -> Path:
    path = out / name / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def read_log(name: str, out: Path = RESULTS) -> list[Record]:
    return [json.loads(line) for line in (out / name / "runs.jsonl").read_text().splitlines()]


#: Lessons with real people. Not an experiment: ``taskmaster watch`` adds to this log.
REAL_PEOPLE = "real_people"


def save_lesson(record: Record, out: Path = RESULTS) -> None:
    """Add one lesson with a real person to the log. Earlier lessons are never touched."""
    path = out / REAL_PEOPLE / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as log:
        log.write(json.dumps(record) + "\n")


def real_lessons(out: Path = RESULTS) -> list[Record]:
    return read_log(REAL_PEOPLE, out) if (out / REAL_PEOPLE / "runs.jsonl").exists() else []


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


def drop_spot_note(goal: Goal, start: Layout) -> str:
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


# --------------------------------------------------------------------------- #
# Simulated tables and demonstrations
# --------------------------------------------------------------------------- #

BLOCKS = ("red_cube", "green_cube", "blue_cube")
#: Where the bowl's centre can be, (low, high) in metres.
BOWL_X = (0.42, 0.54)
BOWL_Y = (0.18, 0.28)


def random_layout(rng: np.random.Generator) -> dict[str, Spot]:
    """A random table: three blocks at least 10 cm apart, and the bowl."""
    layout: dict[str, Spot] = {BOWL: (float(rng.uniform(*BOWL_X)), float(rng.uniform(*BOWL_Y)))}
    for name in BLOCKS:
        while name not in layout:
            spot = random_spot(rng)
            clear_of_bowl = distance(spot, layout[BOWL]) > BOWL_RADIUS + 0.06
            if clear_of_bowl and is_free(spot, layout, name, clearance=0.10):
                layout[name] = spot
    return layout


def random_spot(rng: np.random.Generator) -> Spot:
    return float(rng.uniform(*WORK_X)), float(rng.uniform(*WORK_Y))


def random_goal(kind: str, rng: np.random.Generator) -> Goal:
    subject, reference = (str(n) for n in rng.permutation(BLOCKS)[:2])
    if kind == "in_bowl":
        return Goal(kind, subject)
    if kind == "at_position":
        while True:
            spot = random_spot(rng)
            nearest_bowl = (float(np.clip(spot[0], *BOWL_X)), float(np.clip(spot[1], *BOWL_Y)))
            # Keep off the bowl's patch, or on most tables the spot would be taken.
            if distance(spot, nearest_bowl) > BOWL_RADIUS + BLOCK_SIZE:
                return Goal(kind, subject, spot=spot)
    return Goal(kind, subject, reference)


def demonstrate(goal: Goal, rng: np.random.Generator, noise: float = 0.0) -> Demonstration:
    """A person with ``goal`` in mind acts it out once on a fresh random table.

    They start from a table where the goal is not yet true and put the block
    down anywhere that makes it true. ``noise`` is the camera's error in metres
    (one standard deviation), added to every position in both pictures.
    """
    for _ in range(1000):
        before = random_layout(rng)
        if satisfied(goal, before):
            continue
        for _ in range(200):
            spot = random_spot(rng)
            if goal.kind == "at_position":  # aim at the spot, within about 5 mm
                assert goal.spot is not None
                spot = (goal.spot[0] + rng.normal(0, 0.005), goal.spot[1] + rng.normal(0, 0.005))
            after = {**before, goal.subject: spot}
            if goal.kind != "in_bowl" and satisfied(Goal("in_bowl", goal.subject), after):
                continue  # nobody who means "left of blue" drops it in the bowl
            if satisfied(goal, after) and is_free(spot, before, goal.subject):
                return Demonstration(jitter(before, rng, noise), jitter(after, rng, noise))
    raise RuntimeError(f"no random table allows anyone to demonstrate {goal}")


def jitter(layout: Layout, rng: np.random.Generator, noise: float) -> dict[str, Spot]:
    return {
        name: (float(x + rng.normal(0, noise)), float(y + rng.normal(0, noise)))
        for name, (x, y) in layout.items()
    }


class SimulatedUser:
    """A pretend person with a goal in their head.

    They act it out and answer questions truthfully. The goal is private: a
    learner is only ever handed demonstrations and answers, never this object.
    """

    def __init__(self, goal: Goal, rng: np.random.Generator, noise: float = 0.0) -> None:
        self.__goal = goal
        self.__rng = rng
        self.__noise = noise

    def demonstrate(self) -> Demonstration:
        return demonstrate(self.__goal, self.__rng, self.__noise)

    def answer(self, question: Question) -> Answer:
        for number, option in enumerate(question.options):
            if option.covers(self.__goal):
                return number
        return "neither"


# --------------------------------------------------------------------------- #
# Phase 3: demonstration -> question -> arm
# --------------------------------------------------------------------------- #

#: Camera error assumed in simulated demonstrations: 5 mm on every coordinate.
NOISE = 0.005


@lru_cache(maxsize=4)
def shared_robot(blocks: tuple[str, ...] = BLOCKS) -> Robot:
    """One simulated robot per process. ``set_layout`` fully resets it every time."""
    return Robot.from_config(SceneConfig(cube_colors=tuple(nice(b) for b in blocks)))


def fresh_table(goal: Goal, rng: np.random.Generator) -> dict[str, Spot]:
    """A new random table where ``goal`` is not already true but is possible.

    "Possible" means some free spot would satisfy it. Tables where it is impossible
    would measure our luck, not our method; they have their own tests.
    """
    for _ in range(1000):
        layout = random_layout(rng)
        if not satisfied(goal, layout) and act.possible_spots(goal, layout):
            return layout
    raise RuntimeError(f"no random table allows {goal}")


def acting_trial(job: tuple[str, int]) -> Record:
    """One full run: a person shows once, answers questions, the arm does it elsewhere."""
    kind, seed = job
    rng = np.random.default_rng([3, KINDS.index(kind), seed])
    wanted = random_goal(kind, rng)
    person = SimulatedUser(wanted, rng, noise=NOISE)
    table = fresh_table(wanted, rng)

    dialogue = Dialogue(infer([person.demonstrate()]))
    decision = converse(dialogue, person.answer)
    robot = shared_robot()
    act.set_layout(robot, table)
    outcome = act.achieve(robot, decision)
    end = act.read_layout(robot)
    return {
        "kind": kind,
        "seed": seed,
        "wanted": wanted.to_dict(),
        "chosen": decision.goal.to_dict() if decision.goal else None,
        "right_goal": decision.goal is not None and same_goal(decision.goal, wanted),
        "questions": dialogue.questions_asked,
        "status": outcome.status,
        "reason": outcome.reason,
        "success": satisfied(wanted, end),
        "start": table,
        "end": end,
    }


def run_acting(seeds: int = 20, out: Path = RESULTS) -> list[Record]:
    records = run_parallel(acting_trial, [(kind, seed) for kind in KINDS for seed in range(seeds)])
    write_log("acting", records, out)
    return records


def acting_report(out: Path = RESULTS) -> str:
    records = read_log("acting", out)
    rows = []
    for kind in (*KINDS, "all"):
        group = [r for r in records if kind in (r["kind"], "all")]
        wins = sum(r["success"] for r in group)
        rows.append(
            [
                kind,
                f"{wins}/{len(group)}",
                wilson(wins, len(group)).pct(),
                f"{sum(r['right_goal'] for r in group)}/{len(group)}",
                f"{sum(r['right_goal'] and not r['success'] for r in group)}",
                f"{sum(r['questions'] for r in group) / len(group):.2f}",
            ]
        )
    header = ["goal type", "success", "rate [95% Wilson interval]", "right goal"]
    table = markdown_table([*header, "right goal, arm failed", "questions per run"], rows)
    failures = [
        f"- {r['kind']} seed {r['seed']}: wanted {Goal.from_dict(r['wanted'])}, chose "
        f"{Goal.from_dict(r['chosen']) if r['chosen'] else 'nothing'}, {r['status']} {r['reason']}"
        for r in records
        if not r["success"]
    ]
    return table + "\n\nFailures:\n" + ("\n".join(failures) or "- none")


# --------------------------------------------------------------------------- #
# Phase 4: pretend photographs instead of simulator positions
# --------------------------------------------------------------------------- #

TILTS = (35, 50, 70, 88)  # camera angle above the horizon, in degrees


def camera_trial(job: tuple[int, str, int]) -> Record:
    """One picture: how far off is each detected position?"""
    tilt, light, seed = job
    rng = np.random.default_rng([4, tilt, list(LIGHTS).index(light), seed])
    truth = random_layout(rng)
    view = random_view(rng, tilt)
    seen = observe(render(truth, view, light, rng))
    return {
        "test": "position",
        "tilt": tilt,
        "light": light,
        "seed": seed,
        "problems": seen.problems,
        "error_mm": {
            name: round(1000 * distance(truth[name], seen.layout[name]), 2)
            if name in seen.layout
            else None
            for name in truth
        },
    }


def picture_to_arm_trial(job: tuple[str, int]) -> Record:
    """The whole system on pictures only: photos -> goal -> question -> photo -> arm.

    Simulator positions are used just to draw the photos and to judge the result.
    """
    kind, seed = job
    rng = np.random.default_rng([44, KINDS.index(kind), seed])
    wanted = random_goal(kind, rng)
    person = SimulatedUser(wanted, rng)  # no added noise: the pictures bring their own
    light = str(rng.choice(list(LIGHTS)))
    view = random_view(rng, float(rng.uniform(35, 88)))

    def photograph(layout: Layout) -> dict[str, Spot]:
        return observe(render(layout, view, light, rng)).layout

    shown = person.demonstrate()
    dialogue = Dialogue(infer([Demonstration(photograph(shown.before), photograph(shown.after))]))
    decision = converse(dialogue, person.answer)

    table = fresh_table(wanted, rng)
    robot = shared_robot()
    act.set_layout(robot, table)
    outcome = act.achieve(robot, decision, seen=photograph(table))
    return {
        "test": "picture_to_arm",
        "kind": kind,
        "seed": seed,
        "light": light,
        "tilt": round(view.tilt),
        "wanted": wanted.to_dict(),
        "chosen": decision.goal.to_dict() if decision.goal else None,
        "right_goal": decision.goal is not None and same_goal(decision.goal, wanted),
        "questions": dialogue.questions_asked,
        "status": outcome.status,
        "reason": outcome.reason,
        "success": satisfied(wanted, act.read_layout(robot)),
    }


def run_camera(seeds: int = 10, out: Path = RESULTS) -> list[Record]:
    pictures = [(tilt, light, s) for tilt in TILTS for light in LIGHTS for s in range(seeds)]
    records = run_parallel(camera_trial, pictures)
    records += run_parallel(picture_to_arm_trial, [(k, s) for k in KINDS for s in range(seeds)])
    write_log("camera", records, out)
    return records


def camera_report(out: Path = RESULTS) -> str:
    records = read_log("camera", out)
    pictures = [r for r in records if r["test"] == "position"]

    def row(name: str, group: list[Record]) -> list[str]:
        errors = [e for r in group for e in r["error_mm"].values()]
        found = np.array([e for e in errors if e is not None])
        middle, high = np.percentile(found, [50, 95])
        return [
            name,
            f"{len(found)}/{len(errors)}",
            f"{middle:.1f}",
            f"{high:.1f}",
            f"{found.max():.1f}",
        ]

    rows = [row(f"camera {t} degrees up", [r for r in pictures if r["tilt"] == t]) for t in TILTS]
    rows += [row(f"{li} light", [r for r in pictures if r["light"] == li]) for li in LIGHTS]
    rows.append(row("all pictures", pictures))
    header = ["condition", "things found", "median error (mm)", "95% within (mm)", "worst (mm)"]
    text = markdown_table(header, rows)

    runs = [r for r in records if r["test"] == "picture_to_arm"]
    rows = []
    for kind in (*KINDS, "all"):
        group = [r for r in runs if kind in (r["kind"], "all")]
        wins = sum(r["success"] for r in group)
        right = sum(r["right_goal"] for r in group)
        asked = sum(r["questions"] for r in group) / len(group)
        rate = wilson(wins, len(group)).pct()
        rows.append([kind, f"{wins}/{len(group)}", rate, f"{right}/{len(group)}", f"{asked:.2f}"])
    header = ["goal type", "success", "rate [95% Wilson interval]", "right goal", "questions"]
    text += "\n\nFrom pictures alone to a moved block:\n\n" + markdown_table(header, rows)
    for r in runs:
        if not r["success"]:
            chosen = Goal.from_dict(r["chosen"]) if r["chosen"] else "nothing"
            text += f"\n- {r['kind']} seed {r['seed']}: wanted {Goal.from_dict(r['wanted'])}, "
            text += f"chose {chosen}, {r['status']} {r['reason']}"
    return text


# --------------------------------------------------------------------------- #
# Phase 5: how few demonstrations and questions are enough?
# --------------------------------------------------------------------------- #

MAX_DEMOS = 5


def copy_final_position(demonstrations: Sequence[Demonstration]) -> Inference:
    """Baseline: put the block exactly where the person last put it."""
    for demo in reversed(demonstrations):
        for name in demo.moved()[:1]:
            goal = Goal("at_position", name, spot=demo.after[name])
            return Inference((RankedGoal(goal, 1.0),))
    return Inference(())


#: Method -> (how it reads demonstrations, when it asks).
METHODS: dict[str, tuple[Callable[[Sequence[Demonstration]], Inference], Policy]] = {
    "copy position": (copy_final_position, "never"),
    "best guess": (infer, "never"),
    "always ask": (infer, "always"),
    "ask when unsure": (infer, "when_unsure"),
}


def start_learning(method: str, demonstrations: Sequence[Demonstration]) -> Dialogue:
    """Everything a learner is ever given: which method it is, and what it saw."""
    understand, policy = METHODS[method]
    return Dialogue(understand(demonstrations), policy)


def methods_trial(job: tuple[str, int]) -> Record:
    """One simulated person, tried with 1 to 5 demonstrations and all four methods.

    Every method sees the same demonstrations and is tested on the same new table,
    so differences come from the method and not from luck.
    """
    kind, seed = job
    rng = np.random.default_rng([5, KINDS.index(kind), seed])
    wanted = random_goal(kind, rng)
    person = SimulatedUser(wanted, rng, noise=NOISE)
    demos = [person.demonstrate() for _ in range(MAX_DEMOS)]
    table = fresh_table(wanted, rng)
    robot = shared_robot()

    tried: dict[Goal, tuple[act.Outcome, bool]] = {}

    def carry_out(decision: Decision) -> tuple[act.Outcome, bool]:
        """Run the arm. The simulator is repeatable, so equal goals run only once."""
        if decision.goal is None:
            return act.Outcome("not_clear", decision.reason), False
        if decision.goal not in tried:
            act.set_layout(robot, table)
            outcome = act.achieve(robot, decision)
            tried[decision.goal] = outcome, satisfied(wanted, act.read_layout(robot))
        return tried[decision.goal]

    results = []
    for count in range(1, MAX_DEMOS + 1):
        for method in METHODS:
            dialogue = start_learning(method, demos[:count])
            answers = []
            while (decision := dialogue.decide()).status == "ask":
                assert decision.question is not None
                answers.append(person.answer(decision.question))
                dialogue.answer(answers[-1])
            outcome, success = carry_out(decision)
            results.append(
                {
                    "method": method,
                    "demos": count,
                    "chosen": decision.goal.to_dict() if decision.goal else None,
                    "right_goal": decision.goal is not None and same_goal(decision.goal, wanted),
                    "answers": answers,
                    "status": outcome.status,
                    "reason": outcome.reason,
                    "success": success,
                }
            )
    return {
        "kind": kind,
        "seed": seed,
        "wanted": wanted.to_dict(),
        "demonstrations": [{"before": d.before, "after": d.after} for d in demos],
        "table": table,
        "results": results,
    }


def run_methods(seeds: int = 20, out: Path = RESULTS) -> list[Record]:
    records = run_parallel(methods_trial, [(k, s) for s in range(seeds) for k in KINDS])
    write_log("methods", records, out)
    return records


def what_happened(result: Record) -> str:
    """Sort every run into one bin, keeping wrong goals apart from arm trouble."""
    if result["chosen"] is None:
        return "no goal"
    if not result["right_goal"]:
        return "wrong goal, lucky" if result["success"] else "wrong goal"
    return "success" if result["success"] else "right goal, arm failed"


OUTCOMES = ("success", "right goal, arm failed", "wrong goal, lucky", "wrong goal", "no goal")


def flatten(records: Sequence[Record]) -> list[Record]:
    return [{"kind": r["kind"], "seed": r["seed"], **x} for r in records for x in r["results"]]


def rate(rows: Sequence[Record], key: str) -> Interval:
    return wilson(sum(bool(r[key]) for r in rows), len(rows))


def methods_report(out: Path = RESULTS) -> str:
    runs = flatten(read_log("methods", out))
    cells = {
        (m, n): [r for r in runs if r["method"] == m and r["demos"] == n]
        for m in METHODS
        for n in range(1, MAX_DEMOS + 1)
    }
    size = len(cells["best guess", 1])
    demos = [f"{n} demo{'s' * (n > 1)}" for n in range(1, MAX_DEMOS + 1)]

    def table(cell: Callable[[list[Record]], str]) -> str:
        rows = [[m, *(cell(cells[m, n]) for n in range(1, MAX_DEMOS + 1))] for m in METHODS]
        return markdown_table(["method", *demos], rows)

    parts = [
        f"Each cell is {size} simulated people ({size // len(KINDS)} per goal type). "
        "Brackets are 95% Wilson intervals.",
        "**Goal accuracy:** did it understand what the person wanted?",
        table(lambda rows: rate(rows, "right_goal").pct(0)),
        "**Task success:** was the person's real goal true on the new table afterwards?",
        table(lambda rows: rate(rows, "success").pct(0)),
        "**Questions asked** per person, on average (with a 95% interval of the mean).",
        table(lambda rows: fmt_mean([float(len(r["answers"])) for r in rows])),
        "**What happened to each run,** all numbers of demonstrations together. A lucky "
        "wrong goal misunderstood the person but satisfied them by chance.",
    ]
    rows = []
    for method in METHODS:
        bins = [what_happened(r) for r in runs if r["method"] == method]
        rows.append([method, *(str(bins.count(o)) for o in OUTCOMES), str(len(bins))])
    parts.append(markdown_table(["method", *OUTCOMES, "total"], rows))

    parts.append("**Goal accuracy by goal type** with one demonstration.")
    rows = []
    for kind in KINDS:
        groups = [[r for r in cells[m, 1] if r["kind"] == kind] for m in METHODS]
        rows.append([kind, *(f"{sum(r['right_goal'] for r in g)}/{len(g)}" for g in groups)])
    parts.append(markdown_table(["goal type", *METHODS], rows))
    return "\n\n".join(parts)


def methods_findings(out: Path = RESULTS) -> str:
    """The main results as sentences. The numbers are filled in from the log."""
    runs = flatten(read_log("methods", out))

    def cell(method: str, demos: int) -> list[Record]:
        return [r for r in runs if r["method"] == method and r["demos"] == demos]

    def right(method: str, demos: int) -> str:
        return rate(cell(method, demos), "right_goal").pct(0)

    def asked(method: str, demos: int) -> str:
        rows = cell(method, demos)
        return f"{sum(len(r['answers']) for r in rows) / len(rows):.2f}"

    ours, guess, always = "ask when unsure", "best guess", "always ask"
    target = rate(cell(ours, 1), "right_goal").point
    enough = [
        n for n in range(1, MAX_DEMOS + 1) if rate(cell(guess, n), "right_goal").point >= target
    ]
    wrong = [r for r in runs if r["method"] == ours and r["chosen"] and not r["right_goal"]]
    # Several methods reach the same goal on the same table; count each table once.
    correct = {(r["kind"], r["seed"]) for r in runs if r["right_goal"]}
    broken = {(r["kind"], r["seed"]) for r in runs if r["right_goal"] and not r["success"]}
    lines = [
        f"From ONE demonstration, guessing understood {right(guess, 1)} of simulated people. "
        f"Asking when unsure understood {right(ours, 1)} of simulated people, for "
        f"{asked(ours, 1)} questions per person.",
        f"Without any questions, matching that took {enough[0]} demonstrations."
        if enough
        else f"Without any questions, even {MAX_DEMOS} demonstrations did not match that.",
        f"Asking when unsure needs fewer questions as it sees more: {asked(ours, 1)} per person "
        f"after one demonstration, {asked(ours, 2)} after two, {asked(ours, 3)} after three. "
        f"Always asking still costs {asked(always, 3)} after three.",
        f"Asking when unsure did not understand simulated people better than always asking: "
        f"{right(ours, 1)} against {right(always, 1)} after one demonstration. What it saves is "
        "questions.",
        f"Not asking has a price: our method was confident and wrong in {len(wrong)} of "
        f"{len([r for r in runs if r['method'] == ours])} runs.",
        f"The arm is not the bottleneck. Given the right goal, it failed on {len(broken)} of "
        f"{len(correct)} tables.",
    ]
    return "\n".join(f"- {line}" for line in lines)


def methods_chart(out: Path = RESULTS) -> Path:
    """Three small charts: understanding, success, and what it cost in questions."""
    runs = flatten(read_log("methods", out))
    size = len({(r["kind"], r["seed"]) for r in runs})
    ink, quiet, faint = "#191919", "#666666", "#e4e4e4"
    looks = {
        "copy position": ("#257de0", "s"),
        "best guess": ("#f47230", "^"),
        "always ask": ("#00b894", "D"),
        "ask when unsure": ("#f2a600", "o"),
    }
    figure = Figure(figsize=(11, 4.2), facecolor="white")
    panels = figure.subplots(1, 3)
    titles = ("Understood the goal (%)", "Did the task (%)", "Questions per person")
    counts = range(1, MAX_DEMOS + 1)
    for panel, title, key in zip(panels, titles, ("right_goal", "success", None), strict=True):
        for index, method in enumerate(METHODS):
            points, low, high = [], [], []
            for n in counts:
                rows = [r for r in runs if r["method"] == method and r["demos"] == n]
                if key:
                    found = rate(rows, key)
                    values = [100 * v for v in (found.point, found.low, found.high)]
                else:
                    values = list(mean_ci([float(len(r["answers"])) for r in rows]))
                points.append(values[0])
                low.append(values[0] - values[1])
                high.append(values[2] - values[0])
            colour, marker = looks[method]
            shifted = [n + (index - 1.5) * 0.07 for n in counts]  # so the bars do not overlap
            panel.errorbar(
                shifted,
                points,
                yerr=[low, high],
                color=colour,
                marker=marker,
                markersize=7,
                markeredgecolor="white",
                linewidth=2,
                elinewidth=1,
                label=method,
            )
        panel.set_title(title, loc="left", fontsize=11, color=ink)
        panel.set_xlabel("demonstrations", color=quiet)
        panel.set_xticks(list(counts))
        panel.set_ylim(*((0, 104) if key else (-0.1, None)))
        panel.grid(axis="y", color=faint, linewidth=1)
        panel.set_axisbelow(True)
        panel.tick_params(colors=quiet, length=0)
        for side, spine in panel.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(faint)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=4, frameon=False, labelcolor=ink)
    note = f"{size} simulated people per point, on tables not seen before. Bars: 95% intervals."
    figure.text(0.012, 0.965, note, fontsize=9, color=quiet)
    figure.tight_layout(rect=(0, 0.08, 1, 0.95))
    path = out / "methods.png"
    figure.savefig(path, dpi=130, metadata={"Software": None})
    return path


# --------------------------------------------------------------------------- #
# ML2: how many moves does it take to learn an arrangement? (simulated teacher)
# --------------------------------------------------------------------------- #


def run_learning(seeds: int = 10, out: Path = RESULTS) -> list[Record]:
    records = run_parallel(learning_trial, [(shape, s) for shape in SHAPES for s in range(seeds)])
    write_log("learning", records, out)
    return records


def learning_report(out: Path = RESULTS) -> str:
    records = read_log("learning", out)
    teachers = len({r["seed"] for r in records})

    def cell(shape: str, learner: str, moves: int) -> list[Record]:
        """The results of this learner, one for each simulated teacher."""
        return [
            result
            for r in records
            if r["shape"] == shape
            for result in r["results"]
            if result["learner"] == learner and result["moves"] == moves
        ]

    def right(rows: list[Record]) -> str:
        """The share of right spots, and that of the worst and the best teacher."""
        shares = [
            100 * float(np.mean([mm <= 1000 * CLOSE_ENOUGH for mm in r["off_by_mm"]])) for r in rows
        ]
        return f"{np.mean(shares):.0f}% ({min(shares):.0f} to {max(shares):.0f})"

    def chance(rows: list[Record]) -> str:
        if "times_chance" not in rows[0]:
            return "-"
        # Averages of ratios are taken over their logarithms: x10 and x0.1 cancel out.
        logs = [np.log(value) for r in rows for value in r["times_chance"]]
        typical = float(np.exp(np.mean(logs)))
        return "under x0.01" if typical < 0.01 else f"x{typical:.{0 if typical >= 10 else 1}f}"

    def table(show: Callable[[list[Record]], str], learners: Sequence[str]) -> str:
        header = ["shape", "learner", *(f"{n} move{'s' * (n > 1)}" for n in COUNTS)]
        return markdown_table(
            header,
            [
                [shape, learner, *(show(cell(shape, learner, n)) for n in COUNTS)]
                for shape in SHAPES
                for learner in learners
            ],
        )

    return "\n\n".join(
        [
            f"The teacher is SIMULATED. {teachers} teachers per shape, each with their own moves "
            f"and {NEW_TABLES} new tables. `triangle` has no feature of its own, to show where the "
            "method stops.",
            f"**Best spot:** how often it was within {100 * CLOSE_ENOUGH:.0f} cm of the shape. In "
            "brackets the worst and the best teacher.",
            table(right, LEARNERS),
            f"**All spots:** how much more probable than blind guessing it found {NEW_TABLES} "
            "moves it had not seen (geometric mean; below x1 is worse than guessing).",
            table(chance, LEARNERS[:2]),
        ]
    )


# --------------------------------------------------------------------------- #
# ML3: the same with moves that a real person recorded at the webcam
# --------------------------------------------------------------------------- #


def run_owner(seeds: int = 10, out: Path = RESULTS, demos: Path = DEMOS) -> list[Record]:
    """``seeds`` is the number of random picks of training moves, besides the first moves."""
    moves = read_demos(demos)
    jobs = []
    for shape in SHAPES:
        shown, tests = (demonstrations(moves, shape, use) for use in ("train", "test"))
        if shown and tests:
            jobs += [(shape, draw, shown, tests) for draw in range(seeds + 1)]
    records = run_parallel(real_trial, jobs)
    write_log("owner", records, out)
    return records


def _hits(record: Record, learner: str, moves: int) -> Interval | None:
    """On how many test tables the best spot was right. None if there were too few moves."""
    for r in record["results"]:
        if (r["learner"], r["moves"]) == (learner, moves):
            return wilson(
                sum(mm <= 1000 * CLOSE_ENOUGH for mm in r["off_by_mm"]), record["test_moves"]
            )
    return None


def owner_report(out: Path = RESULTS) -> str:
    records = read_log("owner", out)
    if not records:
        return "No training and test moves of a real person have been recorded yet."
    parts = [
        "One real person, one webcam. The test moves were recorded in a separate session and "
        f"never used for training. **Best spot** is within {100 * CLOSE_ENOUGH:.0f} cm of the "
        "shape, measured with the positions the camera saw."
    ]
    for shape in dict.fromkeys(r["shape"] for r in records):
        first, *picks = [r for r in records if r["shape"] == shape]
        rows = []
        for learner in LEARNERS:
            cells = []
            for n in REAL_COUNTS:
                found = _hits(first, learner, n)
                cells.append(f"{found.k}/{found.n}" if found else "-")
            rows.append([learner, *cells])
        header = ["learner", *(f"{n} move{'s' * (n > 1)}" for n in REAL_COUNTS)]
        parts += [
            f"### {shape}: {first['training_moves']} moves to train on, "
            f"{first['test_moves']} to test",
            "Trained on the first moves, in the order they were recorded:",
            markdown_table(header, rows),
        ]
        gate = _hits(first, "our model", GATE_MOVES)
        if gate:
            parts.append(f"Our model with {GATE_MOVES} moves: {gate.k}/{gate.n} = {gate.pct()}.")
        if picks:
            rows = []
            for learner in LEARNERS:
                cells = []
                for n in REAL_COUNTS:
                    shares = [100 * f.point for r in picks if (f := _hits(r, learner, n))]
                    cells.append(
                        f"{np.mean(shares):.0f}% ({min(shares):.0f} to {max(shares):.0f})"
                        if shares
                        else "-"
                    )
                rows.append([learner, *cells])
            parts += [
                f"Trained on {len(picks)} random picks of the moves instead (average, and in "
                "brackets the worst and the best pick):",
                markdown_table(header, rows),
            ]
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# One command for every table and chart
# --------------------------------------------------------------------------- #

EXPERIMENTS: dict[str, tuple[Callable[..., list[Record]], Callable[[Path], str], str]] = {
    "relations": (run_relations, relations_report, "Phase 0: lang2act's relations, unchanged"),
    "acting": (run_acting, acting_report, "Phase 3: one demonstration, questions, then the arm"),
    "camera": (run_camera, camera_report, "Phase 4: positions from drawn pictures"),
    "methods": (run_methods, methods_report, "Phase 5: when should a robot ask?"),
    "learning": (run_learning, learning_report, "ML2: learning an arrangement from moves"),
    "owner": (run_owner, owner_report, "ML3: learning from a real person's moves"),
}


def write_report(out: Path = RESULTS) -> Path:
    """Rebuild every table and chart from the logs in ``out``. Runs no experiment."""
    methods_chart(out)
    parts = ["# Results", "Written by `taskmaster eval report` from the logs in this folder."]
    for name, (_, report, title) in EXPERIMENTS.items():
        parts += [f"## {title}", f"From `{name}/runs.jsonl`.", report(out)]
        if name == "methods":
            parts.append("![Goal accuracy, task success and questions by method](methods.png)")
    path = out / "REPORT.md"
    path.write_text("\n\n".join(parts) + "\n")
    return path


def people_report(out: Path = RESULTS) -> str:
    """How it did with real people, from the log that ``taskmaster watch`` writes."""
    return "\n\n".join(filter(None, [lessons_report(out), arrangements_report(out)]))


def arrangements_report(out: Path = RESULTS) -> str:
    """How often the arm made an arrangement that a real person had taught. The ruler is
    the simulator's own table. Tables where it was already there do not count."""
    tries = [
        (lesson["learned"], entry)
        for lesson in real_lessons(out)
        if (lesson["learned"] or {}).get("shape") in SHAPES
        for entry in lesson["arm"]
        if entry["job"] == "goal" and entry["status"] != "already_done"
    ]
    if not tries:
        return ""

    def right(goal: Record, entry: Record) -> bool:
        table = entry["table"]
        spot = np.array([table[goal["subject"]]])
        miss = off_by(goal["shape"], spot, *other_two(table, goal["subject"]))[0]
        return entry["status"] == "done" and bool(miss <= CLOSE_ENOUGH)

    rows = []
    for shape in dict.fromkeys(goal["shape"] for goal, _ in tries):
        mine = [(goal, entry) for goal, entry in tries if goal["shape"] == shape]
        made = wilson(sum(right(*one) for one in mine), len(mine))
        said = [entry["meant"] for _, entry in mine if "meant" in entry]
        yes = f"{sum(said)} of {len(said)}" if said else "never asked or not answered"
        rows.append([shape, f"{made.k}/{made.n} = {made.pct()}", yes])
    limit = f"within {100 * CLOSE_ENOUGH:.0f} cm"
    return "Arrangements that a person had taught, made by the simulated arm:\n\n" + (
        markdown_table(["arrangement", f"right, {limit}", "the person said yes"], rows)
    )


def lessons_report(out: Path = RESULTS) -> str:
    """The lessons themselves: was the goal understood, and at what cost?"""
    lessons = real_lessons(out)
    done = [r for r in lessons if r["finished"]]
    stopped = len(lessons) - len(done)
    if not done:
        return "No finished lessons with real people have been recorded yet."

    def right(lesson: Record) -> bool:
        wanted, learned = lesson["wanted"], lesson["learned"]
        return bool(
            wanted and learned and same_goal(Goal.from_dict(wanted), Goal.from_dict(learned))
        )

    # A lesson can only be judged if the person wrote down their goal before moving.
    judged = [r for r in done if r["wanted_given"]]
    correct = wilson(sum(map(right, judged)), len(judged)) if judged else None
    parts = [
        markdown_table(
            ["with real people", "result"],
            [
                ["people", str(len({r["person"] for r in done}))],
                ["lessons", str(len(done))],
                [
                    "goal was right",
                    f"{correct.k}/{correct.n} = {correct.pct()}" if correct else "not known",
                ],
                [
                    "questions per lesson, on average",
                    f"{sum(r['questions'] for r in done) / len(done):.2f}",
                ],
            ],
        ),
    ]
    if correct:
        parts.append(
            "The bracket is a 95% Wilson interval. It treats every lesson as independent, so "
            "with several lessons by the same person the real uncertainty is larger."
        )
    if len(judged) < len(done):
        parts.append(
            f"In {len(done) - len(judged)} of the {len(done)} lessons the person did not write "
            "down their goal first, so nobody can say whether it was right."
        )
    if stopped:
        parts.append(
            f"{stopped} more lesson{'s were' if stopped > 1 else ' was'} stopped by the person "
            "before the program had settled on a goal, and cannot be judged."
        )
    return "\n\n".join(parts)


README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"
#: Real people have their own markers, outside those of the simulated results.
PEOPLE_START, PEOPLE_END = "<!-- people:start -->", "<!-- people:end -->"
OWNER_START, OWNER_END = "<!-- owner:start -->", "<!-- owner:end -->"


def readme_results(out: Path = RESULTS) -> str:
    """The README's results section, computed from the logs like everything else."""

    def share(name: str, rows: Sequence[Record]) -> str:
        found = rate(rows, "success")
        return f"| {name} | {found.k}/{found.n} | {found.pct()} |"

    acting, camera = read_log("acting", out), read_log("camera", out)
    pictures = [r for r in camera if r["test"] == "position"]
    errors = [e for r in pictures for e in r["error_mm"].values()]
    found = [e for e in errors if e is not None]
    middle, high = np.percentile(found, [50, 95])
    return "\n\n".join(
        [
            "**What we found, with simulated people**",
            methods_findings(out),
            methods_report(out),
            "![Goal accuracy, task success and questions by method](results/methods.png)",
            "**The parts on their own**",
            "| what | success | rate [95% Wilson interval] |\n| --- | --- | --- |\n"
            + "\n".join(
                [
                    share("lang2act's four relations, unchanged", read_log("relations", out)),
                    share("one demonstration, questions, then the arm", acting),
                    share(
                        "the same, seeing only drawn pictures",
                        [r for r in camera if r["test"] == "picture_to_arm"],
                    ),
                ]
            ),
            f"**Camera, on {len(pictures)} drawn pictures (not a real camera):** found "
            f"{len(found)} of {len(errors)} objects; median error {middle:.1f} mm, 95% within "
            f"{high:.1f} mm, worst {max(found):.1f} mm.",
        ]
    )


def update_readme(readme: Path = Path("README.md"), out: Path = RESULTS) -> bool:
    """Replace the marked results sections. Returns False if the main one is missing."""
    text = readme.read_text() if readme.exists() else ""
    if README_START not in text or README_END not in text:
        return False
    text = _between(README_START, README_END, text, readme_results(out))
    if PEOPLE_START in text and PEOPLE_END in text:
        text = _between(PEOPLE_START, PEOPLE_END, text, people_report(out))
    if OWNER_START in text and OWNER_END in text:
        report = owner_report(out).replace("\n### ", "\n#### ")
        text = _between(OWNER_START, OWNER_END, text, report)
    readme.write_text(text)
    return True


def _between(start: str, end: str, text: str, new: str) -> str:
    before, after = text.split(start)[0], text.split(end)[1]
    return f"{before}{start}\n{new}\n{end}{after}"
