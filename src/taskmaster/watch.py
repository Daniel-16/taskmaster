"""Watch a person live through the webcam, and have the robot copy them.

Nobody types a goal and nobody presses a key to take a picture. The program keeps
looking, and works out by itself when something has been done:

0. You show it three of your own things, once (see things.py). Or use coloured cubes.
1. You move one of them with your hand.
2. When your hand is gone and the table is still, it compares the table with how it
   was before. The robot copies exactly what you did.
3. If your move could mean several things, it asks. One key answers.
4. You mix up the blocks. The robot now does what you MEANT on the new table.

Your hand itself is not followed. While it hides a block the program waits, and only
looks at where the blocks were before and after.
"""

from __future__ import annotations

import time
from collections.abc import Callable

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


class Lesson:
    """The live session. Everything it touches is passed in, so it can be tested.

    ``read`` takes a picture, ``show`` displays one, ``key`` returns the key pressed
    (255 for none), and ``perform`` makes the arm achieve a goal from a layout.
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
    ) -> None:
        self.read, self.show, self.key = read, show, key
        self.perform, self.say, self.clock = perform, say, clock
        self.things = things  # None = look for the red, green and blue cubes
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

        demo = self.watch_one_move(start)
        self.tell(f"You moved {nice(demo.moved()[0])}. The robot is copying you.")
        self.act(start, copy_of(demo), "copied you")

        decision = converse(Dialogue(infer([demo])), self.ask)
        if decision.goal is None:
            self.tell(decision.reason)
            return
        goal = decision.goal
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
            self.act(table, goal, "did it")

    def watch_one_move(self, start: dict[str, Spot]) -> Demonstration:
        """Wait for the person to move exactly one block."""
        while True:
            after = self.wait_until_still("Now move ONE thing. I am watching.", unlike=start)
            demo = Demonstration(start, after)
            if len(demo.moved()) == 1:
                return demo
            self.tell("That was not one thing, so I take this as the new start.")
            start = after

    def act(self, layout: dict[str, Spot], goal: Goal, success: str) -> None:
        outcome = self.perform(layout, goal)
        if outcome.status == "done":
            self.tell(f"The robot {success}.")
        else:
            self.tell(f"The robot says: {outcome.status}. {outcome.reason}")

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
        self, prompt: str, pause: float = PAUSE, unlike: Layout | None = None
    ) -> dict[str, Spot]:
        """Keep looking until the table is still (and differs from ``unlike``)."""
        stillness = Stillness()
        while True:
            image, seen, pressed = self.look([prompt], self.see)
            if pressed == ord("t"):
                raise NewLesson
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
