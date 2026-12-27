"""Record a person showing an arrangement, move after move (``taskmaster show line``).

This is where the training data comes from. The arm stays out of it, so it goes quickly:

1. You mix up the three things.
2. You put ONE of them into place, for example in a line with the other two.
3. When your hand is gone, the move is saved. Back to 1.

No key is needed. If something went wrong (a mix was taken for a move, or you slipped),
u removes the last move. No pictures are saved, only where the things were.
"""

from __future__ import annotations

import datetime
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .goals import Spot, nice
from .infer import Demonstration
from .things import Things
from .watch import MIXING_PAUSE, Lesson

Use = Literal["train", "test"]
Record = dict[str, Any]

DEMOS = Path("results/arrangements/demos.jsonl")


def check_name(name: str) -> str:
    """Arrangements are single lower-case words, so a file and a command can name them."""
    if not re.fullmatch(r"[a-z][a-z_]*", name):
        raise ValueError(f"call it something like line or l_shape, not {name!r}")
    return name


class DemoFile:
    """The recorded moves on disk. This session can take back its own, and no others."""

    def __init__(self, path: Path = DEMOS) -> None:
        self.path = path
        self.earlier = read_demos(path)
        self.session = max((r["session"] for r in self.earlier), default=0) + 1
        self.mine: list[Record] = []

    def add(self, arrangement: str, use: Use, demo: Demonstration) -> None:
        self.mine.append(
            {
                "arrangement": arrangement,
                "use": use,
                "session": self.session,
                "day": datetime.date.today().isoformat(),
                "moved": demo.moved()[0],
                "before": demo.before,
                "after": demo.after,
            }
        )
        self._write()

    def undo(self) -> bool:
        """Remove the last move of this session. False if there is none."""
        if not self.mine:
            return False
        self.mine.pop()
        self._write()
        return True

    def count(self, arrangement: str, use: Use) -> int:
        records = [*self.earlier, *self.mine]
        return sum(r["arrangement"] == arrangement and r["use"] == use for r in records)

    def _write(self) -> None:
        """Write a new file and swap it in, so a crash cannot leave half a file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fresh = self.path.with_suffix(".tmp")
        fresh.write_text("".join(json.dumps(r) + "\n" for r in [*self.earlier, *self.mine]))
        fresh.replace(self.path)


def read_demos(path: Path = DEMOS) -> list[Record]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def demonstrations(records: list[Record], arrangement: str, use: Use) -> list[Demonstration]:
    """The recorded moves of one arrangement, ready for training or for testing."""

    def layout(raw: dict[str, list[float]]) -> dict[str, Spot]:
        return {name: (x, y) for name, (x, y) in raw.items()}

    return [
        Demonstration(layout(r["before"]), layout(r["after"]))
        for r in records
        if r["arrangement"] == arrangement and r["use"] == use
    ]


class Showing(Lesson):
    """A live session that records moves. It watches exactly like ``taskmaster watch``."""

    def __init__(
        self,
        read: Callable[[], np.ndarray],
        show: Callable[[np.ndarray], None],
        key: Callable[[], int],
        arrangement: str,
        use: Use,
        file: DemoFile,
        things: Things | None = None,
        **rest: Any,
    ) -> None:
        super().__init__(read, show, key, None, things=things, **rest)  # None = no arm
        self.arrangement, self.use, self.file = arrangement, use, file

    # ``wait_until_still`` shows these lines, and passes on every key that was pressed.

    def lines(self) -> list[str]:
        purpose = "to learn from" if self.use == "train" else "to TEST with"
        return [
            f"{self.arrangement}: {len(self.file.mine)} saved now, {purpose}. u = undo, q = stop"
        ]

    def press(self, key: int) -> None:
        if key == ord("u"):
            self.tell("Removed the last move." if self.file.undo() else "Nothing to remove.")

    def one_lesson(self) -> None:
        self.names = set()
        start = self.wait_until_still("Take your hands away, please.", keys=self)
        self.names = set(start)
        while True:
            demo = self.watch_one_move(start)
            self.file.add(self.arrangement, self.use, demo)
            self.tell(f"Saved move {len(self.file.mine)}: you moved {nice(demo.moved()[0])}.")
            start = self.wait_until_mixed(demo.after)

    def watch_one_move(self, start: dict[str, Spot]) -> Demonstration:
        """Wait for the person to move exactly one thing."""
        prompt = f"Now put ONE thing into place: {self.arrangement}."
        while True:
            after = self.wait_until_still(prompt, unlike=start, keys=self)
            demo = Demonstration(start, after)
            if len(demo.moved()) == 1:
                return demo
            self.tell("That was not one thing, so I take this as the new start.")
            start = after

    def wait_until_mixed(self, last: dict[str, Spot]) -> dict[str, Spot]:
        """A new table. Two things must have moved, or the next move would teach little new."""
        prompt, seen = "Mix up all the things, then take your hands away.", last
        while True:
            seen = self.wait_until_still(prompt, MIXING_PAUSE, unlike=seen, keys=self)
            if len(Demonstration(last, seen).moved()) > 1:
                self.tell("New table.")
                return seen
            prompt = "Move another one too, then take your hands away."
