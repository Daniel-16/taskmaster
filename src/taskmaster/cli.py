"""The ``taskmaster`` command."""

from __future__ import annotations

import argparse
from pathlib import Path


def cmd_eval(args: argparse.Namespace) -> int:
    from . import evaluate

    out = Path(args.out)
    evaluate.run_relations(args.seeds or 20, out)
    print(evaluate.relations_report(out))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="taskmaster", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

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
