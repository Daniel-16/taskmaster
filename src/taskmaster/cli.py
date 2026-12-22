"""The ``taskmaster`` command."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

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


def cmd_teach(args: argparse.Namespace) -> int:
    from . import evaluate

    rng = np.random.default_rng(args.seed)
    wanted: Goal = evaluate.random_goal(args.simulate, rng)
    demos = [evaluate.demonstrate(wanted, rng) for _ in range(args.demos)]
    print("Positions are metres in the robot's frame; +y is the ROBOT'S left.\n")
    for number, demo in enumerate(demos, 1):
        show_layouts(number, demo)
    print()
    show_inference(infer(demos))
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
    teach.set_defaults(run=cmd_teach)

    ev = commands.add_parser("eval", help="run an experiment, log it, print its table")
    ev.add_argument("experiment", choices=["relations"])
    ev.add_argument("--seeds", type=int, help="how many layouts per condition")
    ev.add_argument("--out", default="results", help="where logs are written")
    ev.set_defaults(run=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
