"""The ``taskmaster`` command."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .ask import Answer, Dialogue, Question, converse
from .goals import KINDS, Goal
from .infer import Demonstration, Inference, infer


def show_layouts(number: int, demo: Demonstration) -> None:
    print(f"Demonstration {number}")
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


def cmd_teach(args: argparse.Namespace) -> int:
    from . import evaluate

    rng = np.random.default_rng(args.seed)
    wanted: Goal = evaluate.random_goal(args.simulate, rng)
    person = evaluate.SimulatedUser(wanted, rng)
    demos = [person.demonstrate() for _ in range(args.demos)]
    print("Positions are metres in the robot's frame; +y is the ROBOT'S left.\n")
    for number, demo in enumerate(demos, 1):
        show_layouts(number, demo)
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
    print(f"\n(The simulated person secretly wanted: {wanted})")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from . import evaluate

    out = Path(args.out)
    evaluate.run_relations(args.seeds or 20, out)
    print(evaluate.relations_report(out))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="taskmaster", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    teach = commands.add_parser("teach", help="learn a goal from demonstrations")
    teach.add_argument("--simulate", choices=KINDS, required=True, help="act out this kind of goal")
    teach.add_argument("--demos", type=int, default=1, help="how many demonstrations")
    teach.add_argument("--seed", type=int, default=0, help="which random tables")
    teach.add_argument("--interactive", action="store_true", help="you answer the questions")
    teach.set_defaults(run=cmd_teach)

    ev = commands.add_parser("eval", help="run an experiment, log it, print its table")
    ev.add_argument("experiment", choices=["relations"])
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
