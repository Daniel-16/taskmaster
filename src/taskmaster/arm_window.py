"""The simulated arm in its own window, kept open next to the live camera picture."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
from lang2act.robot import Robot, ViewerHook

from . import act, evaluate
from .act import Outcome
from .ask import Decision
from .goals import BOWL, Goal, Spot, nice
from .observe import QUIT, write_text


class PacedViewer(ViewerHook):
    """lang2act's window, able to start its clock again and to skip pictures.

    It plays at real speed by comparing the simulator's clock with the wall clock.
    We wait for the person between moves, after which it would rush to catch up.
    A slow laptop cannot draw two windows at 60 pictures a second, so when the arm
    falls behind we draw it less often. Its motion is the same either way.
    """

    _next_drawing = 0.0

    def start_clock(self, simulated_time: float) -> None:
        self._t0, self._sim_t0 = time.perf_counter(), simulated_time

    def __call__(self, model: Any, data: Any) -> None:
        now = time.perf_counter()
        late = (now - self._t0) - (data.time - self._sim_t0)
        if late > 0.05:
            if now < self._next_drawing:
                return
            self._next_drawing = now + 0.08
            self._i = self._every - 1  # draw on this very step
        super().__call__(model, data)


class ArmWindow:
    """Opens on the first move, then plays every move in the same window."""

    #: Seconds between camera pictures while the arm moves.
    CAMERA_EVERY = 0.25

    def __init__(
        self,
        read: Callable[[], np.ndarray],
        show: Callable[[np.ndarray], None],
        key: Callable[[], int],
        colours: Callable[[], dict[str, tuple[float, float, float]]] = dict,
        window: bool = True,
    ) -> None:
        self.read, self.show, self.key = read, show, key
        self.colours, self.window = colours, window
        self.stand_ins: dict[str, str] = {}  # your thing -> the cube that plays its part
        self.robot: Robot | None = None
        self.viewer: PacedViewer | None = None
        self._next_picture = 0.0

    def perform(self, layout: dict[str, Spot], goal: Goal) -> Outcome:
        """Set the simulated table to ``layout`` and make ``goal`` true on it."""
        names = [name for name in layout if name != BOWL]
        if set(names) - set(self.stand_ins) or self.robot is None:
            self.close()
            self._cast(names)
            self.robot = evaluate.shared_robot(tuple(self.stand_ins[n] for n in names))
            for name, colour in self.colours().items():
                self.robot.model.geom(self.stand_ins[name]).rgba[:3] = colour
            if self.window:
                self.viewer = PacedViewer(self.robot.model, self.robot.data)
        layout = {self.stand_ins.get(name, name): spot for name, spot in layout.items()}
        goal = replace(
            goal,
            subject=self.stand_ins[goal.subject],
            reference=self.stand_ins[goal.reference] if goal.reference else None,
        )
        self.robot.hooks = []  # do not play the resetting of the table
        # The simulator always has a bowl. If none was seen, park it out of the way.
        act.set_layout(self.robot, {BOWL: (0.0, 0.42), **layout})
        if self.viewer is not None:
            self.viewer.start_clock(float(self.robot.data.time))
            self.robot.hooks = [self.viewer, self._keep_camera_alive]
        outcome = act.achieve(self.robot, Decision("clear", goal=goal), layout)
        return replace(outcome, reason=self._in_your_words(outcome.reason))

    def layout(self) -> dict[str, Spot]:
        """Where your things are on the simulated table now."""
        assert self.robot is not None
        now = act.read_layout(self.robot)
        return {name: now[cube] for name, cube in self.stand_ins.items()}

    def _cast(self, names: list[str]) -> None:
        """lang2act only has red, green and blue cubes, so each plays one of your things."""
        if set(names) <= set(evaluate.BLOCKS):
            self.stand_ins = {name: name for name in names}
        else:
            self.stand_ins = dict(zip(names, evaluate.BLOCKS, strict=False))

    def _in_your_words(self, text: str) -> str:
        """Say "yellow" where the simulator says "red", if red plays your yellow thing."""
        yours = {nice(cube): nice(name) for name, cube in self.stand_ins.items()}
        return re.sub(r"\b(red|green|blue)\b", lambda m: yours.get(m[0], m[0]), text)

    def _keep_camera_alive(self, model: Any, data: Any) -> None:
        """Keep showing the camera, so its window does not freeze and no old pictures
        pile up while the arm is busy."""
        now = time.perf_counter()
        if now < self._next_picture:
            return
        self._next_picture = now + self.CAMERA_EVERY
        picture = self.read().copy()
        write_text(
            picture,
            "Watch the robot. I look at your table again when it is done.",
            (10, picture.shape[0] - 14),
            (120, 255, 120),
        )
        self.show(picture)
        if self.key() & 0xFF in QUIT:
            raise KeyboardInterrupt

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
        if self.robot is not None:
            self.robot.hooks = []
        self.robot = self.viewer = None
