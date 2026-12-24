"""Watch a person live through the webcam, and have the robot copy them.

Nobody types a goal and nobody presses a key to take a picture. The program keeps
looking, and works out by itself when something has been done:

0. You show it three of your own things, once (see things.py). Or use coloured cubes.
1. You move one of them with your hand.
2. When your hand is gone and the table is still, it compares the table with how it
   was before. The robot copies exactly what you did.
3. If your move could mean several things, it asks. One key answers.
4. You mix up the blocks. The robot now does what you MEANT on the new table.

To measure how well this works with real people, you can say what you have in mind with
the number keys before you move. That is only written down, to compare with afterwards.
The robot never gets to use it, and never waits for it: a move always counts.

Your hand itself is not followed. While it hides a block the program waits, and only
looks at where the blocks were before and after.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np

from .act import Outcome
from .ask import Answer, Dialogue, Question, converse
from .goals import BOWL, BOWL_RADIUS, Goal, Layout, Spot, distance, nice
from .infer import MOVED, Demonstration, infer
from .observe import QUIT, Observation, draw_overlay, observe, write_text
from .things import Things

#: How long the table must be still before we believe the person has finished.
PAUSE = 1.2
#: Longer while the blocks are being mixed, as that takes several moves.
MIXING_PAUSE = 2.5
#: A block that shifts less than this between two pictures is standing still.
WOBBLE = 0.01
#: Something is moving if this share of the table's pixels changed...
MOVING_SHARE = 0.01
#: ...by more than this much in red, green or blue (of 255).
MOVING_CHANGE = 15

#: What a person can say they have in mind, and the goal kind it stands for.
IN_MIND = {
    "left of": "left_of",
    "right of": "right_of",
    "behind": "behind",
    "in front of": "in_front_of",
    "close to": "near",
    "in the bowl": "in_bowl",
    "that exact spot": "at_position",
    "something else": None,
}

#: How many things to get to know.
HOW_MANY = 3

Perform = Callable[[dict[str, Spot], Goal], Outcome]
See = Callable[[np.ndarray], Observation]


class NewLesson(Exception):
    """The person pressed t to teach something else."""


class Stillness:
    """Decides when the table has stopped changing."""

    def __init__(self) -> None:
        self._last: np.ndarray | None = None
        self._since = 0.0
        self._layouts: list[dict[str, Spot]] = []

    def update(
        self, image: np.ndarray, seen: Observation, now: float, pause: float
    ) -> dict[str, Spot] | None:
        """The layout, once nothing has moved for ``pause`` seconds. Otherwise None."""
        small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
        last, self._last = self._last, small
        if (
            seen.camera is None  # a hand over a marker, for example
            or last is None
            or self._something_moves(last, small, seen, image.shape)
            or (self._layouts and not self._same(seen.layout))
        ):
            self._layouts, self._since = [], now
            return None
        self._layouts.append(seen.layout)
        if now - self._since < pause:
            return None
        # Averaging several pictures removes most of the camera's flicker.
        return {
            name: tuple(np.mean([layout[name] for layout in self._layouts], axis=0).tolist())
            for name in seen.layout
        }

    def _same(self, layout: Layout) -> bool:
        first = self._layouts[0]
        return set(first) == set(layout) and all(
            distance(first[name], layout[name]) < WOBBLE for name in first
        )

    @staticmethod
    def _something_moves(
        last: np.ndarray, now: np.ndarray, seen: Observation, shape: tuple[int, ...]
    ) -> bool:
        """Compare two pictures, on the table only: you may move around behind it."""
        table = seen.camera.to_pixels([(x, y, 0.0) for x, y in seen.frame.values()])
        table = table * [now.shape[1] / shape[1], now.shape[0] / shape[0]]
        mask = np.zeros(now.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, table.round().astype(np.int32), 1)
        # Any colour channel counts: skin and wood can be equally bright.
        changed = cv2.absdiff(last, now).max(axis=2)[mask > 0] > MOVING_CHANGE
        return bool(changed.mean() > MOVING_SHARE)


def changed(before: Layout, after: Layout) -> bool:
    return any(distance(before[name], after[name]) > MOVED for name in before)


def copy_of(demo: Demonstration) -> Goal:
    """Literally what the person did: this block, to that very place."""
    name = demo.moved()[0]
    spot = demo.after[name]
    if BOWL in demo.after and distance(spot, demo.after[BOWL]) <= BOWL_RADIUS:
        return Goal("in_bowl", name)
    return Goal("at_position", name, spot=spot)


class InMind:
    """The goal a person has in mind, picked with number keys while the program watches.

    It only holds what was pressed so far. Nothing waits for it, so somebody who ignores
    it, or moves something halfway through, simply has no goal written down.
    """

    def __init__(self, names: Sequence[str]) -> None:
        self.names = [name for name in names if name != BOWL]
        self.has_bowl = BOWL in names
        self.picked: list[str] = []  # the thing, then where, then compared to what

    @property
    def given(self) -> bool:
        if len(self.picked) < 2:
            return False
        return len(self.picked) == 3 or not self._needs_reference(self.picked[1])

    @staticmethod
    def _needs_reference(where: str) -> bool:
        return IN_MIND[where] not in ("in_bowl", "at_position", None)

    def _options(self) -> list[str]:
        """What can be picked now."""
        if not self.picked:
            return self.names
        others = [name for name in self.names if name != self.picked[0]]
        if len(self.picked) == 2:
            return others
        return [
            where
            for where, kind in IN_MIND.items()
            if (self.has_bowl or kind != "in_bowl") and (others or not self._needs_reference(where))
        ]

    def press(self, key: int) -> None:
        options = [] if self.given else self._options()
        if ord("1") <= key < ord("1") + len(options):
            self.picked.append(options[key - ord("1")])

    def lines(self) -> list[str]:
        """What to show on the screen."""
        so_far = " ".join(nice(word) for word in self.picked)
        if self.given:
            return [f"Written down, the robot is not told: {so_far}."]
        if not self.picked:
            question = "If you like, first say what you will do. What will you move?"
        elif len(self.picked) == 1:
            question = f"Where do you want {so_far}? Left means the robot's left."
        else:
            question = f"{so_far} what?"
        options = enumerate(self._options(), 1)
        return [question, "   ".join(f"{n} = {nice(option)}" for n, option in options)]

    def goal(self, demo: Demonstration) -> Goal | None:
        """The goal, once the move is made: only then is "that exact spot" known.

        None if nothing was written down, or if it was "something else".
        """
        if not self.given or IN_MIND[self.picked[1]] is None:
            return None
        subject, where = self.picked[:2]
        kind = str(IN_MIND[where])
        reference = self.picked[2] if self._needs_reference(where) else None
        spot = demo.after[subject] if kind == "at_position" else None
        return Goal(kind, subject, reference, spot)


class Lesson:
    """The live session. Everything it touches is passed in, so it can be tested.

    ``read`` takes a picture, ``show`` displays one, ``key`` returns the key pressed
    (255 for none), and ``perform`` makes the arm achieve a goal from a layout. If
    ``save`` is given, it gets a record of every lesson, and the person can write down
    what they have in mind before each move.
    """

    def __init__(
        self,
        read: Callable[[], np.ndarray],
        show: Callable[[np.ndarray], None],
        key: Callable[[], int],
        perform: Perform,
        say: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
        things: Things | None = None,
        save: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.read, self.show, self.key = read, show, key
        self.perform, self.say, self.clock = perform, say, clock
        self.things = things  # None = look for the red, green and blue cubes
        self.save = save
        self.names: set[str] = set()  # what was on the table at the start
        self.news = ""  # the last thing that happened, kept on screen

    def run(self) -> None:
        """Teach, copy, repeat. Ends only when the person quits (KeyboardInterrupt)."""
        while True:
            try:
                if self.things is not None and len(self.things.known) < HOW_MANY:
                    self.meet(self.things)
                self.one_lesson()
            except NewLesson:
                self.tell("Starting again.")

    def meet(self, things: Things) -> None:
        """Get to know the person's things."""
        if not things.on_paper:
            self.meet_one_by_one(things)
            return
        prompt = f"Put {HOW_MANY} things on the paper, not touching. Then take your hands away."
        while True:
            image = self.picture_when_still(prompt, things.see_anything, HOW_MANY)
            if things.meet(image, HOW_MANY):
                break
            if things.trouble != self.news:
                self.tell(things.trouble)
        self.tell(f"Got it. I call them: {', '.join(things.names)}.")

    def meet_one_by_one(self, things: Things) -> None:
        """With markers the table can have any colour, so first look at it empty."""
        prompt = "Clear the table (leave the markers), then press SPACE."
        while True:
            _, seen, pressed = self.look([prompt], things.find_table)
            if pressed == ord(" ") and seen.camera is not None:
                break
        while not things.remember_empty_table(
            self.picture_when_still("Hold on, I am looking at the empty table.", things.find_table)
        ):
            pass
        while len(things.known) < HOW_MANY:
            number = len(things.known) + 1
            prompt = (
                f"Put down thing {number} of {HOW_MANY}: anything small with its own colour. "
                "Leave the others where they are."
            )
            image = self.picture_when_still(prompt, things.see_anything, number)
            if things.learn(image):
                self.tell(f"Got it. I call this one: {things.names[-1]}.")
            elif things.trouble != self.news:
                self.tell(things.trouble)

    def one_lesson(self) -> None:
        self.names = set()
        start = self.wait_until_still("Take your hands away, please.")
        self.names = set(start)
        self.tell("I see " + ", ".join(nice(name) for name in start) + ".")

        in_mind = InMind(list(start)) if self.save else None
        demo = self.watch_one_move(start, in_mind)
        wanted = in_mind.goal(demo) if in_mind else None
        record: dict[str, Any] = {
            "wanted": wanted.to_dict() if wanted else None,
            "wanted_given": bool(in_mind and in_mind.given),  # None can be "something else"
            "learned": None,
            "questions": 0,
            "finished": False,  # until it has learned a goal, or given up
            "arm_succeeded": None,  # until there was a new table to try the goal on
            "arm": [],
        }
        try:
            self.copy_and_repeat(start, demo, record)
        finally:  # also when the person presses t or q
            if self.save:
                self.save(record)

    def copy_and_repeat(
        self, start: dict[str, Spot], demo: Demonstration, record: dict[str, Any]
    ) -> None:
        """Copy the move, learn what was meant, and do that on every new table.

        What happens is written into ``record``. Nothing is ever read from it.
        """
        self.tell(f"You moved {nice(demo.moved()[0])}. The robot is copying you.")
        copied = self.act(start, copy_of(demo), "copied you")
        record["arm"].append({"job": "copy", "status": copied.status, "reason": copied.reason})

        dialogue = Dialogue(infer([demo]))
        try:
            decision = converse(dialogue, self.ask)
        finally:
            record["questions"] = dialogue.questions_asked
        record["finished"] = True
        if decision.goal is None:
            self.tell(decision.reason)
            return
        goal = decision.goal
        record["learned"] = goal.to_dict()
        self.say(f"Learned: {goal}")
        self.news = f"I learned: {goal}."

        table = demo.after
        while True:
            table = self.wait_until_still(
                "Mix them up. The robot will do it again. t = teach something new",
                MIXING_PAUSE,
                unlike=table,
            )
            self.tell(f"New table. The robot is doing: {goal}.")
            did = self.act(table, goal, "did it")
            record["arm"].append({"job": "goal", "status": did.status, "reason": did.reason})
            if did.status != "already_done":  # then there was nothing for the arm to do
                record["arm_succeeded"] = did.ok and record["arm_succeeded"] is not False

    def watch_one_move(
        self, start: dict[str, Spot], in_mind: InMind | None = None
    ) -> Demonstration:
        """Wait for the person to move exactly one block. Keys go to ``in_mind``."""
        prompt = "Now move ONE thing. I am watching."
        while True:
            after = self.wait_until_still(prompt, unlike=start, in_mind=in_mind)
            demo = Demonstration(start, after)
            if len(demo.moved()) == 1:
                return demo
            self.tell("That was not one thing, so I take this as the new start.")
            start = after

    def act(self, layout: dict[str, Spot], goal: Goal, success: str) -> Outcome:
        outcome = self.perform(layout, goal)
        if outcome.status == "done":
            self.tell(f"The robot {success}.")
        else:
            self.tell(f"The robot says: {outcome.status}. {outcome.reason}")
        return outcome

    # --- looking ------------------------------------------------------------------- #

    def picture_when_still(self, prompt: str, see: See, at_least: int = 0) -> np.ndarray:
        """The picture, once nothing moves and enough things are on the table."""
        stillness = Stillness()
        while True:
            image, seen, _ = self.look([prompt], see)
            layout = stillness.update(image, seen, self.clock(), PAUSE)
            if layout is not None and len(layout) >= at_least:
                return image

    def wait_until_still(
        self,
        prompt: str,
        pause: float = PAUSE,
        unlike: Layout | None = None,
        in_mind: InMind | None = None,
    ) -> dict[str, Spot]:
        """Keep looking until the table is still (and differs from ``unlike``)."""
        stillness = Stillness()
        while True:
            lines = in_mind.lines() if in_mind else []
            image, seen, pressed = self.look([*lines, prompt], self.see)
            if pressed == ord("t"):
                raise NewLesson
            if in_mind:
                in_mind.press(pressed)
            layout = stillness.update(image, seen, self.clock(), pause)
            if layout is None or not set(layout) - {BOWL}:
                continue
            if self.names - set(layout):
                continue  # something is still hidden; the screen says what
            layout = {n: s for n, s in layout.items() if not self.names or n in self.names}
            if unlike is None or changed(unlike, layout):
                return layout

    def ask(self, question: Question) -> Answer:
        """Show a question on the live picture until a key answers it."""
        self.say(question.text)
        choices = [f"{n} = {option.text}" for n, option in enumerate(question.options, 1)]
        no = "neither" if len(question.options) == 2 else "no"
        lines = [question.text, "   ".join([*choices, f"n = {no}", "d = I don't know"])]
        while True:
            pressed = self.look(lines, self.see)[2]
            if pressed == ord("t"):
                raise NewLesson
            if pressed == ord("n"):
                return "neither"
            if pressed == ord("d"):
                return "unsure"
            if ord("1") <= pressed < ord("1") + len(question.options):
                return pressed - ord("1")

    def see(self, image: np.ndarray) -> Observation:
        return observe(image) if self.things is None else self.things.see(image)

    def look(self, lines: list[str], see: See) -> tuple[np.ndarray, Observation, int]:
        """Take a picture, show it with what was detected and ``lines`` underneath."""
        image = self.read()
        seen = see(image)
        picture = draw_overlay(image, seen)
        lines = [line for line in (self.news, *lines) if line]
        for row, line in enumerate(reversed(lines)):
            at = (10, image.shape[0] - 14 - 28 * row)
            write_text(picture, line, at, (120, 255, 120) if row == 0 else (255, 255, 255))
        self.show(picture)
        pressed = self.key() & 0xFF
        if pressed in QUIT:
            raise KeyboardInterrupt
        return image, seen, pressed

    def tell(self, news: str) -> None:
        self.say(news)
        self.news = news
