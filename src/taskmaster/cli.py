"""The ``taskmaster`` command."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .ask import Answer, Decision, Dialogue, Question, converse
from .goals import BOWL, KINDS, Goal, Spot
from .infer import Demonstration, Inference, infer
from .observe import CameraError, Observation, observe, side_note

GOAL_FILE = "runs/goal.json"
EXPERIMENTS = ("relations", "acting", "camera", "methods", "learning", "owner")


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


def look(args: argparse.Namespace, titles: list[str]) -> list[Observation]:
    """Take one picture per title, from image files or by key press at the webcam."""
    from .observe import capture, open_webcam, show_window, wait_for_key

    taken = []
    if args.images:
        for path in args.images:
            image = cv2.imread(path)
            if image is None:
                raise CameraError(f"I cannot read the picture {path}.")
            taken.append((path, observe(image)))
    else:
        read = open_webcam(args.camera)
        for title in titles:
            seen = capture(title, read, show_window, wait_for_key)
            if seen is None:
                raise KeyboardInterrupt  # they pressed q
            taken.append((title, seen))
            print(f"Took the picture: {title}")
    for title, seen in taken:
        for problem in seen.problems:
            print(f"Note, {title}: {problem}")
        if seen.camera is None:
            raise CameraError("I need all four markers to know where things are.")
        print(f"{title}: {side_note(seen.camera)}.")
    return [seen for _, seen in taken]


def demonstrations_from_camera(args: argparse.Namespace) -> list[Demonstration]:
    if args.images and len(args.images) % 2:
        raise CameraError("Pictures come in pairs: before, after, before, after, ...")
    count = len(args.images) // 2 if args.images else args.demos
    titles = [f"Demo {n + 1} {when}" for n in range(count) for when in ("BEFORE", "AFTER")]
    seen = [s.layout for s in look(args, titles)]
    return [Demonstration(seen[i], seen[i + 1]) for i in range(0, len(seen), 2)]


def simulated_table(goal: Goal, seed: int) -> dict[str, Spot]:
    from . import evaluate

    rng = np.random.default_rng(seed)
    try:
        return evaluate.fresh_table(goal, rng)  # one where there is something to do
    except RuntimeError:
        return evaluate.random_layout(rng)  # an impossible goal: let the arm say why


def cmd_markers(args: argparse.Namespace) -> int:
    from .observe import write_marker_sheet

    write_marker_sheet(Path(args.out))
    print(f"Wrote {args.out}: page 1 has the four markers, page 2 the bowl disc.")
    print("Print both at 100% scale and follow the instructions on them.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Achieve the taught goal on a new random table."""
    from lang2act.robot import make_hooks

    from . import act, evaluate

    path = Path(args.goal)
    if not path.exists():
        print(f"No goal at {path}. Teach one first: taskmaster teach")
        return 1
    goal = Goal.from_dict(json.loads(path.read_text()))
    if args.images or args.camera is not None:
        seen = look(args, ["The table to work on"])[-1].layout
    else:
        seen = simulated_table(goal, args.seed)
    blocks = tuple(name for name in seen if name != BOWL)
    if not blocks:
        print("I see no blocks.")
        return 1
    robot = evaluate.shared_robot(blocks)
    # The simulator always has a bowl. If none was seen, park it out of the way.
    start = {BOWL: (0.0, 0.42), **seen}
    already_running = set(threading.enumerate())
    robot.hooks = make_hooks(robot.model, robot.data, viewer=args.viewer)
    try:
        act.set_layout(robot, start)
        print(f"Goal: {goal}")
        outcome = act.achieve(robot, Decision("clear", goal=goal), seen)
        show_layouts("Table before and after", Demonstration(start, act.read_layout(robot)))
        print(f"Result: {outcome.status}. {outcome.reason}".rstrip())
    finally:
        robot.close()
    status = 0 if outcome.ok else 1
    wait_for_window(set(threading.enumerate()) - already_running, status)
    return status


def person_number(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError("use a number from 1, never a name")
    return int(text)


def cmd_watch(args: argparse.Namespace) -> int:
    """Watch the person live, let the arm copy what they do, and save every lesson."""
    from . import evaluate
    from .arm_window import ArmWindow
    from .arrange import load_models
    from .observe import open_webcam, show_window, wait_for_key
    from .things import Things
    from .watch import Lesson

    try:
        learned = load_models()
    except ValueError as error:  # the file was made by an older version
        print(error)
        return 1
    read = open_webcam(args.camera)
    saved = 0

    def save(lesson: dict[str, Any]) -> None:
        nonlocal saved
        evaluate.save_lesson({"person": args.person, **lesson})
        saved += 1

    things = None if args.cubes else Things(paper=not args.markers)
    colours = things.colours if things else dict
    arm = ArmWindow(read, show_window, wait_for_key, colours, learned=learned)
    print(f"Lessons are saved as person {args.person}. Somebody else? Add --person 2, 3, ...")
    if learned:
        shapes = ", ".join(f"{name} ({model.moves} moves)" for name, model in learned.items())
        print(f"You taught me: {shapes}. More: taskmaster show, then taskmaster learn")
    print("Watching. Press q in the camera window to stop.")
    lesson = Lesson(
        read,
        show_window,
        wait_for_key,
        arm,
        things=things,
        save=save,
        learned=learned,
    )
    already_running = set(threading.enumerate())
    try:
        lesson.run()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        arm.close()
        cv2.destroyAllWindows()
        if saved:
            log = evaluate.RESULTS / evaluate.REAL_PEOPLE / "runs.jsonl"
            print(f"Saved {saved} lesson(s) of person {args.person} to {log}.")
            print("To put them in the README: taskmaster eval report")
    wait_for_window(set(threading.enumerate()) - already_running, 0)
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    """Record a person showing an arrangement again and again."""
    from .observe import open_webcam, show_window, wait_for_key
    from .show import DemoFile, Showing
    from .things import Things

    read = open_webcam(args.camera)
    file = DemoFile()
    use = "test" if args.test else "train"
    if not any(r["arrangement"] == args.arrangement for r in file.earlier):
        print(f"A new arrangement: {args.arrangement}.")
    print("Watching. Mix, put one thing into place, and repeat. Press q in the window to stop.")
    things = Things(paper=not args.markers)
    showing = Showing(read, show_window, wait_for_key, args.arrangement, use, file, things)
    try:
        showing.run()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        cv2.destroyAllWindows()
        print(f"Saved {len(file.mine)} move(s) as session {file.session} in {file.path}.")
        counts = ", ".join(f"{file.count(args.arrangement, u)} to {u}" for u in ("train", "test"))
        print(f"{args.arrangement} now has {counts}.")
    return 0


def cmd_learn(args: argparse.Namespace) -> int:
    """Train on the recorded moves, and say what was learned."""
    from .arrange import FEATURES, MODEL_FILE, Arrangement, save_models, train
    from .show import DEMOS, demonstrations, read_demos

    records = read_demos()
    models: dict[str, Arrangement] = {}
    for name in dict.fromkeys(r["arrangement"] for r in records):
        moves = demonstrations(records, name, "train")
        if not moves:
            print(f"{name}: only test moves so far, and those are never learned from.")
            continue
        models[name] = train(moves)
        print(f"{name}: learned from {len(moves)} move(s). What matters most:")
        weights = sorted(
            zip(models[name].weights, FEATURES, strict=True), key=lambda pair: -abs(pair[0])
        )
        for weight, feature in weights[:4]:
            print(f"  {weight:+6.2f}  {feature}")
    if not models:
        print(f"No moves to learn from in {DEMOS}. Record some: taskmaster show line")
        return 1
    save_models(models)
    print(f"Saved all weights to {MODEL_FILE}.")
    return 0


def arrangement_name(text: str) -> str:
    from .show import check_name

    try:
        return check_name(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def wait_for_window(threads: set[threading.Thread], status: int) -> None:
    """Let MuJoCo's window finish drawing before Python shuts down.

    The window draws on its own thread. If the program ends while it is still
    drawing, the graphics library is pulled away underneath it, and the program
    crashes or hangs after its work is done. If the thread will not stop, leave at
    once, skipping the clean-up that would hang.
    """
    for thread in threads:
        thread.join(timeout=3)
    if any(thread.is_alive() for thread in threads):
        sys.stdout.flush()
        os._exit(status)


def cmd_teach(args: argparse.Namespace) -> int:
    from . import evaluate

    person = None
    if args.simulate:
        rng = np.random.default_rng(args.seed)
        wanted: Goal = evaluate.random_goal(args.simulate, rng)
        person = evaluate.SimulatedUser(wanted, rng)
        demos = [person.demonstrate() for _ in range(args.demos)]
    else:
        demos = demonstrations_from_camera(args)
    print("Positions are metres in the robot's frame; +y is the ROBOT'S left.\n")
    for number, demo in enumerate(demos, 1):
        show_layouts(f"Demonstration {number}", demo)
    print()
    found = infer(demos)
    show_inference(found)

    def simulated_reply(question: Question) -> Answer:
        assert person is not None
        reply = person.answer(question)
        said = question.options[reply].text if isinstance(reply, int) else reply
        print(f"\n{question.text}\n> {said}   (simulated answer)")
        return reply

    dialogue = Dialogue(found)
    decision = converse(
        dialogue, simulated_reply if person and not args.interactive else ask_person
    )
    if decision.goal is None:
        print(f"\n{decision.reason} Nothing will move.")
    else:
        print(f"\nGoal after {dialogue.questions_asked} question(s): {decision.goal}")
        save_goal(decision.goal, Path(args.goal))
    if person:
        print(f"\n(The simulated person secretly wanted: {wanted})")
    return 0 if decision.goal else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from . import evaluate

    out = Path(args.out)
    names = [args.experiment]
    if args.experiment in ("all", "report"):
        names = list(evaluate.EXPERIMENTS) if args.experiment == "all" else []
    for name in names:
        run, report, title = evaluate.EXPERIMENTS[name]
        run(args.seeds, out) if args.seeds else run(out=out)
        print(f"{title}\n\n{report(out)}\n")
    if args.experiment in ("all", "report"):
        print(f"Wrote {evaluate.write_report(out)} and {out / 'methods.png'}")
        if out == evaluate.RESULTS and evaluate.update_readme():
            print("Updated the results section of README.md")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="taskmaster", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    watch = commands.add_parser("watch", help="the webcam watches you and the robot copies you")
    watch.add_argument("--camera", type=int, default=0, metavar="N", help="webcam number")
    watch.add_argument(
        "--person",
        type=person_number,
        default=1,
        metavar="N",
        help="who is teaching, as a number for the log (default 1)",
    )
    kind = watch.add_mutually_exclusive_group()
    kind.add_argument(
        "--markers",
        action="store_true",
        help="use the four printed markers instead of one blank sheet of A4 paper",
    )
    kind.add_argument(
        "--cubes",
        action="store_true",
        help="use the markers, and red, green and blue 4 cm cubes instead of your own things",
    )
    watch.set_defaults(run=cmd_watch)

    show = commands.add_parser("show", help="show an arrangement to learn, move after move")
    show.add_argument("arrangement", type=arrangement_name, help="its name: line, middle, ...")
    show.add_argument("--test", action="store_true", help="keep these moves for testing only")
    show.add_argument("--camera", type=int, default=0, metavar="N", help="webcam number")
    show.add_argument("--markers", action="store_true", help="printed markers instead of paper")
    show.set_defaults(run=cmd_show)

    learn = commands.add_parser("learn", help="train the model on the moves you have shown")
    learn.set_defaults(run=cmd_learn)

    teach = commands.add_parser("teach", help="learn a goal from demonstrations")
    source = teach.add_mutually_exclusive_group(required=True)
    source.add_argument("--simulate", choices=KINDS, help="a pretend person acts out this goal")
    source.add_argument("--camera", type=int, metavar="N", help="use webcam number N (try 0)")
    source.add_argument("--images", nargs="+", metavar="FILE", help="before after [before after]")
    teach.add_argument("--demos", type=int, default=1, help="how many demonstrations")
    teach.add_argument("--seed", type=int, default=0, help="which random tables")
    teach.add_argument("--interactive", action="store_true", help="you answer the questions")
    teach.add_argument("--goal", default=GOAL_FILE, help="where to save the learned goal")
    teach.set_defaults(run=cmd_teach)

    run = commands.add_parser("run", help="achieve the taught goal on a new table")
    run.add_argument("--goal", default=GOAL_FILE, help="the file that teach saved")
    run.add_argument("--seed", type=int, default=0, help="which random table to start from")
    where = run.add_mutually_exclusive_group()
    where.add_argument("--camera", type=int, metavar="N", help="copy the table webcam N sees")
    where.add_argument("--images", nargs=1, metavar="FILE", help="copy the table in this picture")
    run.add_argument("--viewer", action="store_true", help="open a window and watch the arm")
    run.set_defaults(run=cmd_run)

    markers = commands.add_parser("markers", help="make the sheet of markers to print")
    markers.add_argument("--out", default="markers.pdf")
    markers.set_defaults(run=cmd_markers)

    ev = commands.add_parser("eval", help="run experiments; report = rebuild all tables from logs")
    ev.add_argument("experiment", choices=[*EXPERIMENTS, "all", "report"])
    ev.add_argument("--seeds", type=int, help="how many layouts per condition")
    ev.add_argument("--out", default="results", help="where logs are written")
    ev.set_defaults(run=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except CameraError as error:
        print(f"Camera problem: {error}")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
