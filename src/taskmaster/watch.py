"""Watch a person live through the webcam, and have the robot copy them.

Nobody types a goal and nobody presses a key to take a picture. The program keeps
looking, and works out by itself when something has been done:

0. You show it three of your own things, once (see things.py). Or use coloured cubes.
   The robot's blocks are laid out like yours. That happens once, not for every move.
1. You move something with your hand. When your hand is gone and the table is still, the
   robot moves the same block to the same place, and leaves the others alone.
2. Back to 1, for as long as you like.

Meanwhile it works out what your last move could mean, and shows a question if there are
several answers. Nothing ever waits for you to answer: just go on moving things. If you do
answer, press g and the robot does what you MEANT on the table as it is then. That can also
be an arrangement you taught it before, such as "in a line" (see show.py and arrange.py).

To measure how well this works with real people, you can say what you have in mind with
the number keys before you move. That is only written down, to compare with afterwards.
The robot never gets to use it.

Your hand itself is not followed. While it hides a block the program waits, and only
looks at where the blocks were before and after.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import cv2
import numpy as np

from .act import Outcome
from .arrange import Arrangement
from .ask import Answer, Decision, Dialogue
from .goals import ARRANGEMENT, BOWL, Goal, Layout, Spot, distance, nice
from .infer import MOVED, Demonstration, infer
from .observe import QUIT, Observation, draw_overlay, observe, write_text
from .things import Things

#: How long the table must be still before we believe the person has finished.
PAUSE = 1.2
#: Longer while the blocks are being mixed (see show.py), as that takes several moves.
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
    "in a shape I taught": ARRANGEMENT,
    "something else": None,
}

#: How many things to get to know.
HOW_MANY = 3

See = Callable[[np.ndarray], Observation]


class Keys(Protocol):
    """Something that uses keys while the program watches. Nothing ever waits for it."""

    def lines(self) -> list[str]: ...

    def press(self, key: int) -> None: ...


class Arm(Protocol):
    """The robot, as far as this file is concerned. Its blocks have the names of yours."""

    def lay(self, table: Layout) -> None:
        """Put the blocks where yours are, at once. Only for the very beginning."""

    def match(self, table: Layout, moved: Sequence[str]) -> dict[str, Outcome]:
        """Move the blocks that were moved. The others stay where they are."""
        ...

    def do(self, goal: Goal) -> Outcome:
        """Make a goal true on the robot's table as it is now."""
        ...

    def layout(self) -> dict[str, Spot]:
        """Where the robot's blocks are."""
        ...


class NewLesson(Exception):
    """The person pressed t to start again."""


class DoWhatIMeant(Exception):
    """The person pressed g."""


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


class InMind:
    """The goal a person has in mind, picked with number keys while the program watches.

    It only holds what was pressed so far. Nothing waits for it, so somebody who ignores
    it, or moves something halfway through, simply has no goal written down.
    """

    def __init__(self, names: Sequence[str], shapes: Sequence[str] = ()) -> None:
        self.names = [name for name in names if name != BOWL]
        self.has_bowl = BOWL in names
        self.shapes = list(shapes) if len(self.names) == 3 else []  # that the person taught
        self.picked: list[str] = []  # the thing, then where, then compared to what (or shape)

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
            return self.shapes if IN_MIND[self.picked[1]] == ARRANGEMENT else others
        return [
            where
            for where, kind in IN_MIND.items()
            if (self.has_bowl or kind != "in_bowl")
            and (self.shapes or kind != ARRANGEMENT)
            and (others or not self._needs_reference(where))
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
        elif IN_MIND[self.picked[1]] == ARRANGEMENT:
            question = f"{so_far}: which one?"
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
        if kind == ARRANGEMENT:
            return Goal(kind, subject, shape=self.picked[2])
        reference = self.picked[2] if self._needs_reference(where) else None
        spot = demo.after[subject] if kind == "at_position" else None
        return Goal(kind, subject, reference, spot)


class Move:
    """One move of the person: what it could mean, and what became of it."""

    def __init__(
        self,
        demo: Demonstration,
        in_mind: InMind,
        say: Callable[[str], None],
        learned: Mapping[str, Arrangement] | None = None,
    ) -> None:
        self.demo, self.in_mind, self.say = demo, in_mind, say
        self.dialogue = Dialogue(infer([demo], learned))
        self.tried = False  # did the person ask the robot to do what they meant?
        self.confirmed: bool | None = None  # their y or n
        self.saved = False
        wanted = in_mind.goal(demo)
        self.record: dict[str, Any] = {
            "wanted": wanted.to_dict() if wanted else None,
            "wanted_given": in_mind.given,  # because None can also be "something else"
            "learned": None,
            "questions": 0,
            "finished": False,  # until it has learned a goal, or given up
            "arm_succeeded": None,  # until the robot has tried the goal
            "arm": [],
            "before": demo.before,  # positions, so that a lesson can be learned from later
            "after": demo.after,
        }
        self._think()

    def _think(self) -> None:
        self.decision: Decision = self.dialogue.decide()
        self.record["questions"] = self.dialogue.questions_asked
        if self.decision.question is not None:
            self.say(self.decision.question.text)
            return
        self.record["finished"] = True
        if self.decision.goal is not None:
            self.record["learned"] = self.decision.goal.to_dict()
            self.say(f"Learned: {self.decision.goal}")
        else:
            self.say(self.decision.reason)

    @property
    def goal(self) -> Goal | None:
        return self.decision.goal

    @property
    def answered(self) -> bool:
        return self.dialogue.questions_asked > 0

    @property
    def is_a_lesson(self) -> bool:
        """Did the person take part, or did they only have a move copied?"""
        return self.in_mind.given or self.kept or self.confirmed is not None

    @property
    def kept(self) -> bool:
        """Is this surely what they want? Then a guess about a later move cannot replace it."""
        return self.answered or self.tried or bool(self.confirmed)

    def confirm(self, yes: bool) -> None:
        self.confirmed = yes
        if self.tried:  # then it is about what the robot just did
            self.record["arm"][-1]["meant"] = yes
        self.say(f"I will remember: {self.goal}." if yes else "Then I forget it. Show me again.")

    def question_lines(self) -> list[str]:
        """The open question with its keys, or nothing."""
        question = self.decision.question
        if question is None:
            return []
        choices = [f"{n} = {option.text}" for n, option in enumerate(question.options, 1)]
        no = "neither" if len(question.options) == 2 else "no"
        keys = "   ".join([*choices, f"n = {no}", "d = I don't know"])
        return [f"If you like: {question.text}", keys]

    def answer(self, key: int) -> None:
        question = self.decision.question
        assert question is not None
        answer: Answer
        if key == ord("n"):
            answer = "neither"
        elif key == ord("d"):
            answer = "unsure"
        elif ord("1") <= key < ord("1") + len(question.options):
            answer = key - ord("1")
        else:
            return
        self.dialogue.answer(answer)
        self._think()

    def did(self, job: str, outcome: Outcome, table: Layout | None = None) -> None:
        """Write down how the arm did, and the robot's table afterwards."""
        entry = {"job": job, "status": outcome.status, "reason": outcome.reason}
        self.record["arm"].append(entry | ({"table": dict(table)} if table else {}))
        if job == "goal":
            self.tried = True
            if outcome.status != "already_done":  # then there was nothing for it to do
                self.record["arm_succeeded"] = (
                    outcome.ok and self.record["arm_succeeded"] is not False
                )


class Talk:
    """What the keys do while the program watches for the next move.

    Number keys answer the question about the last move. Without a question, they write
    down what the person has in mind for the next one. g does what was meant. y and n say
    whether a goal is right, before or after the robot has done it.
    """

    def __init__(self, last: Move | None, taught: Move | None, in_mind: InMind) -> None:
        self.last, self._taught, self.in_mind = last, taught, in_mind
        self.judging = False  # did the robot just do it, so that we wonder if it was right?

    @property
    def taught(self) -> Move | None:
        """The move whose goal g will do.

        A goal that the person confirmed is kept, while they mix the things for the next
        try, until they confirm another one, or say that it was wrong.
        """
        moves = (self.last, self._taught)
        new, old = (m if m and m.goal and m.confirmed is not False else None for m in moves)
        if new is None or old is None:
            return new or old
        return new if new.kept or not old.kept else old

    def lines(self) -> list[str]:
        lines = []
        if self.taught is not None:
            goal = self.taught.goal
            if self.judging:
                return [f"Is that what you meant: {goal}?   y = yes   n = no"]
            lines = [f"g = do what you meant, on the table as it is now: {goal}"]
            if self._can_confirm():
                lines.append("y = yes, remember that while I mix   n = no, that is wrong")
        question = self.last.question_lines() if self.last else []
        return [*lines, *(question or self.in_mind.lines())]

    def press(self, key: int) -> None:
        if key == ord("g") and self.taught is not None:
            raise DoWhatIMeant
        if self.taught is not None and key in (ord("y"), ord("n")) and self._can_confirm():
            self.taught.confirm(key == ord("y"))
            self.judging = False
        elif self.last is not None and self.last.decision.question is not None:
            self.last.answer(key)
        else:
            self.in_mind.press(key)

    def _can_confirm(self) -> bool:
        if self.judging:
            return True
        asking = self.last is not None and self.last.decision.question is not None
        return self.taught is not None and not self.taught.kept and not asking


class Lesson:
    """The live session. Everything it touches is passed in, so it can be tested.

    ``read`` takes a picture, ``show`` displays one, ``key`` returns the key pressed
    (255 for none), and ``arm`` is the robot. If ``save`` is given, it gets a record of
    every move that the person said something about. Moves that were only copied are
    not lessons, and are not saved.
    """

    def __init__(
        self,
        read: Callable[[], np.ndarray],
        show: Callable[[np.ndarray], None],
        key: Callable[[], int],
        arm: Arm | None,
        say: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
        things: Things | None = None,
        save: Callable[[dict[str, Any]], None] | None = None,
        learned: Mapping[str, Arrangement] | None = None,
    ) -> None:
        self.read, self.show, self.key = read, show, key
        self.arm, self.say, self.clock = arm, say, clock
        self.things = things  # None = look for the red, green and blue cubes
        self.save = save
        self.learned = learned or {}  # the arrangements that the person taught, by name
        self.names: set[str] = set()  # what was on the table at the start
        self.news = ""  # the last thing that happened, kept on screen

    def run(self) -> None:
        """Copy, move after move. Ends only when the person quits (KeyboardInterrupt)."""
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
        """Lay out the robot's blocks once, then follow the table until t or q."""
        assert self.arm is not None
        self.names = set()
        table = self.wait_until_still("Take your hands away, please.")
        self.names = set(table)
        self.tell("I see " + ", ".join(nice(name) for name in table) + ".")
        self.arm.lay(table)

        last: Move | None = None
        taught: Move | None = None
        try:
            while True:
                talk = Talk(last, taught, InMind(list(table), list(self.learned)))
                new_table = self.wait_for_change(table, talk)
                for done_with in (last, taught):
                    if done_with is not talk.taught:
                        self.finish(done_with)
                last, taught = None, talk.taught
                demo, table = Demonstration(table, new_table), new_table
                last = self.copy(demo, talk.in_mind)
        finally:  # also when the person presses t or q
            for move in (taught, last):
                self.finish(move)

    def wait_for_change(self, table: dict[str, Spot], talk: Talk) -> dict[str, Spot]:
        """The next table. Meanwhile keys can be pressed, but need not."""
        prompt = "Move anything, and take your hand away. The robot copies you.   t = start again"
        while True:
            try:
                return self.wait_until_still(prompt, unlike=table, keys=talk)
            except DoWhatIMeant:
                assert self.arm is not None and talk.taught is not None
                goal = talk.taught.goal
                assert goal is not None
                self.tell(f"The robot is doing what you meant: {goal}.")
                outcome = self.arm.do(goal)
                talk.taught.did("goal", outcome, self.arm.layout())
                talk.judging = outcome.status == "done"
                self.report("The robot did it. Move something, and it follows you again.", outcome)

    def copy(self, demo: Demonstration, in_mind: InMind) -> Move | None:
        """The robot does what the person did. One moved thing may also mean something."""
        assert self.arm is not None
        moved = demo.moved()
        names = " and ".join(nice(name) for name in moved)
        if moved:  # otherwise only the bowl was moved
            self.tell(f"You moved {names}. The robot is copying you.")
        outcomes = self.arm.match(demo.after, moved)
        failed = [outcome for outcome in outcomes.values() if not outcome.ok]
        self.report("The robot copied you.", failed[0] if failed else Outcome("done"))
        if len(moved) != 1:
            return None
        move = Move(demo, in_mind, self.say, self.learned)
        move.did("copy", outcomes.get(moved[0], Outcome("done")))
        return move

    def finish(self, move: Move | None) -> None:
        """Save what became of a move, once, when nothing more can happen to it."""
        if move is not None and self.save and move.is_a_lesson and not move.saved:
            move.saved = True
            self.save(move.record)

    def report(self, success: str, outcome: Outcome) -> None:
        if outcome.status == "done":
            self.tell(success)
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
        self,
        prompt: str,
        pause: float = PAUSE,
        unlike: Layout | None = None,
        keys: Keys | None = None,
    ) -> dict[str, Spot]:
        """Keep looking until the table is still (and differs from ``unlike``)."""
        stillness = Stillness()
        while True:
            lines = keys.lines() if keys else []
            image, seen, pressed = self.look([*lines, prompt], self.see)
            if pressed == ord("t"):
                raise NewLesson
            if keys:
                keys.press(pressed)
            layout = stillness.update(image, seen, self.clock(), pause)
            if layout is None or not set(layout) - {BOWL}:
                continue
            if self.names - set(layout):
                continue  # something is still hidden; the screen says what
            layout = {n: s for n, s in layout.items() if not self.names or n in self.names}
            if unlike is None or changed(unlike, layout):
                return layout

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
