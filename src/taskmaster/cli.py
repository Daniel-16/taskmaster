"""The ``taskmaster`` command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .ask import Answer, Decision, Dialogue, Question, converse
from .goals import KINDS, Goal
from .infer import Demonstration, Inference, infer

GOAL_FILE = "runs/goal.json"


def show_layouts(title: str, demo: Demonstration) -> None:
    print(title)
    for name in demo.after:
        (x0, y0), (x1, y1) = demo.before[name], demo.after[name]
        moved = "  <- moved" if name in demo.moved() else ""
        print(f"  {name:<11} ({x0:.2f}, {y0:+.2f}) -> ({x1:.2f}, {y1:+.2f}){moved}")


def show_inference(found: Inference) -> None:
    for note in found.notes:
        print(f"Note: {note}")
    print("Goals that fit, most likely first:")
    for r in found.ranked:
        print(f"  {r.probability * 100:5.1f}%  {r.goal}")
    if not found.ranked:
        print("  (none)")


def ask_person(question: Question) -> Answer:
    """Put a question to whoever is at the keyboard."""
    print(f"\n{question.text}")
    for number, option in enumerate(question.options, 1):
        print(f"  {number}  {option.text}")
    print("  n  " + ("neither" if len(question.options) == 2 else "no"))
    print("  ?  I don't know")
    while True:
        reply = input("> ").strip().lower()
        if reply.isdigit() and 1 <= int(reply) <= len(question.options):
            return int(reply) - 1
        if reply in ("n", "no", "neither"):
            return "neither"
        if reply in ("?", "unsure", "i don't know"):
            return "unsure"
        print("Please type one of the choices above.")


def save_goal(goal: Goal, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(goal.to_dict(), indent=2) + "\n")
    print(f"Saved to {path}. Next: taskmaster run")


def cmd_run(args: argparse.Namespace) -> int:
    """Achieve the taught goal on a new random table."""
    from lang2act.robot import make_hooks

    from . import act, evaluate

    path = Path(args.goal)
    if not path.exists():
        print(f"No goal at {path}. Teach one first: taskmaster teach")
        return 1
    goal = Goal.from_dict(json.loads(path.read_text()))
    rng = np.random.default_rng(args.seed)
    try:
        start = evaluate.fresh_table(goal, rng)  # one where there is something to do
    except RuntimeError:
        start = evaluate.random_layout(rng)  # an impossible goal: let the arm say why
    robot = evaluate.shared_robot()
    robot.hooks = make_hooks(robot.model, robot.data, viewer=args.viewer)
    try:
        act.set_layout(robot, start)
        print(f"Goal: {goal}")
        outcome = act.achieve(robot, Decision("clear", goal=goal))
        show_layouts("Table before and after", Demonstration(start, act.read_layout(robot)))
        print(f"Result: {outcome.status}. {outcome.reason}".rstrip())
    finally:
        robot.close()
    return 0 if outcome.ok else 1


def cmd_teach(args: argparse.Namespace) -> int:
    from . import evaluate

    rng = np.random.default_rng(args.seed)
    wanted: Goal = evaluate.random_goal(args.simulate, rng)
    person = evaluate.SimulatedUser(wanted, rng)
    demos = [person.demonstrate() for _ in range(args.demos)]
    print("Positions are metres in the robot's frame; +y is the ROBOT'S left.\n")
    for number, demo in enumerate(demos, 1):
        show_layouts(f"Demonstration {number}", demo)
    print()
    found = infer(demos)
    show_inference(found)

    def simulated_reply(question: Question) -> Answer:
        reply = person.answer(question)
        said = question.options[reply].text if isinstance(reply, int) else reply
        print(f"\n{question.text}\n> {said}   (simulated answer)")
        return reply

    dialogue = Dialogue(found)
    decision = converse(dialogue, ask_person if args.interactive else simulated_reply)
    if decision.goal is None:
        print(f"\n{decision.reason} Nothing will move.")
    else:
        print(f"\nGoal after {dialogue.questions_asked} question(s): {decision.goal}")
        save_goal(decision.goal, Path(args.goal))
    print(f"\n(The simulated person secretly wanted: {wanted})")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from . import evaluate

    out = Path(args.out)
    experiments = {
        "relations": (evaluate.run_relations, evaluate.relations_report),
        "acting": (evaluate.run_acting, evaluate.acting_report),
    }
    run, report = experiments[args.experiment]
    run(args.seeds or 20, out)
    print(report(out))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="taskmaster", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    teach = commands.add_parser("teach", help="learn a goal from demonstrations")
    teach.add_argument("--simulate", choices=KINDS, required=True, help="act out this kind of goal")
    teach.add_argument("--demos", type=int, default=1, help="how many demonstrations")
    teach.add_argument("--seed", type=int, default=0, help="which random tables")
    teach.add_argument("--interactive", action="store_true", help="you answer the questions")
    teach.add_argument("--goal", default=GOAL_FILE, help="where to save the learned goal")
    teach.set_defaults(run=cmd_teach)

    run = commands.add_parser("run", help="achieve the taught goal on a new table")
    run.add_argument("--goal", default=GOAL_FILE, help="the file that teach saved")
    run.add_argument("--seed", type=int, default=0, help="which random table to start from")
    run.add_argument("--viewer", action="store_true", help="open a window and watch the arm")
    run.set_defaults(run=cmd_run)

    ev = commands.add_parser("eval", help="run an experiment, log it, print its table")
    ev.add_argument("experiment", choices=["relations", "acting"])
    ev.add_argument("--seeds", type=int, help="how many layouts per condition")
    ev.add_argument("--out", default="results", help="where logs are written")
    ev.set_defaults(run=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
