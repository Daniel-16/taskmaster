"""Goal types, and a plain check for whether a layout satisfies one.

A *layout* is just a dictionary saying where things are on the table, seen from
above, in metres:

    {"red_cube": (0.45, -0.10), "blue_cube": (0.50, 0.05), "bowl": (0.48, 0.27)}

The numbers are in the ROBOT'S frame, the same one lang2act uses. Imagine
standing where the robot stands, looking out over the table:

    +x  points away from you, across the table   ("behind" something = more x)
    +y  points to YOUR left, the robot's left    ("left of" something = more y)

Every other module speaks in these layouts, so the camera, the simulator and the
goal inference can be swapped without the others noticing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

Spot = tuple[float, float]
Layout = Mapping[str, Spot]

BOWL = "bowl"

#: Kind -> which way the subject must be from the reference, as (dx, dy).
DIRECTIONS: dict[str, tuple[int, int]] = {
    "left_of": (0, +1),
    "right_of": (0, -1),
    "behind": (+1, 0),
    "in_front_of": (-1, 0),
}
#: "A left of B" and "B right of A" describe exactly the same tables.
MIRROR = {
    "left_of": "right_of",
    "right_of": "left_of",
    "behind": "in_front_of",
    "in_front_of": "behind",
}
KINDS = (*DIRECTIONS, "near", "in_bowl", "at_position")
#: The eighth kind has no rule in this file. What it means was learned (arrange.py).
ARRANGEMENT = "arrangement"

BLOCK_SIZE = 0.04  # 4 cm cubes, as in lang2act
MIN_GAP = 0.04  # a direction needs at least one block width between centres
NEAR_DISTANCE = 0.12  # "near" = centres at most 12 cm apart
BOWL_RADIUS = 0.09  # lang2act's bowl, inner radius
AT_RADIUS = 0.03  # "at this position" = within 3 cm of it

#: The part of the table we use: (low, high) in metres. lang2act's README gives
#: roughly this area as the arm's dependable workspace.
WORK_X = (0.34, 0.62)
WORK_Y = (-0.32, 0.32)
#: Spacing of the grid used whenever we need to consider "every spot".
GRID_STEP = 0.02


@dataclass(frozen=True)
class Goal:
    """What a person might want. ``subject`` is the block that gets moved."""

    kind: str
    subject: str
    reference: str | None = None  # the other block, for directions and near
    spot: Spot | None = None  # only for at_position
    shape: str | None = None  # only for an arrangement: the name it was taught by

    def __post_init__(self) -> None:
        if self.kind not in (*KINDS, ARRANGEMENT):
            raise ValueError(f"unknown goal kind {self.kind!r}; use one of {KINDS}")
        needs_reference = self.kind in DIRECTIONS or self.kind == "near"
        if needs_reference != (self.reference is not None):
            raise ValueError(f"{self.kind} and reference={self.reference!r} do not go together")
        if self.reference == self.subject:
            raise ValueError("a block cannot be its own reference")
        if (self.kind == "at_position") != (self.spot is not None):
            raise ValueError(f"{self.kind} and spot={self.spot!r} do not go together")
        if (self.kind == ARRANGEMENT) != (self.shape is not None):
            raise ValueError(f"{self.kind} and shape={self.shape!r} do not go together")

    @property
    def anchor(self) -> str:
        """What the goal is measured from: a block, the bowl, both others, or a fixed spot."""
        if self.kind == "in_bowl":
            return BOWL
        if self.kind == ARRANGEMENT:
            return "others"
        return self.reference or "spot"

    def __str__(self) -> str:
        subject = nice(self.subject)
        if self.kind == "in_bowl":
            return f"{subject} in the bowl"
        if self.shape == "middle":
            return f"{subject} in the middle of the others"
        if self.shape is not None:
            return f"{subject} making a {self.shape.replace('_', ' ')} with the others"
        if self.kind == "at_position":
            assert self.spot is not None
            return f"{subject} at the spot ({self.spot[0]:.2f}, {self.spot[1]:.2f})"
        words = {"near": "close to", "in_front_of": "in front of"}
        return (
            f"{subject} {words.get(self.kind, self.kind.replace('_', ' '))} {nice(self.reference)}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "subject": self.subject,
            "reference": self.reference,
            "spot": list(self.spot) if self.spot else None,
            **({"shape": self.shape} if self.shape else {}),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Goal:
        spot = d.get("spot")
        return cls(
            d["kind"],
            d["subject"],
            d.get("reference"),
            tuple(spot) if spot else None,
            d.get("shape"),
        )


def nice(name: str | None) -> str:
    """``red_cube`` -> ``red``: how a person would say it."""
    return str(name).removesuffix("_cube")


def distance(a: Spot, b: Spot) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def satisfied(goal: Goal, layout: Layout, slack: float = 0.0) -> bool:
    """Is ``goal`` true of this layout?

    ``slack`` (metres) moves the boundary. Positive is forgiving, for measured
    positions that may be slightly off. Negative is strict: true with room to
    spare. A goal about something missing from the layout is not satisfied.
    """
    if goal.kind == ARRANGEMENT:
        raise ValueError("no rule says when that is true: ask the learned model")
    here = layout.get(goal.subject)
    if here is None:
        return False

    if goal.kind == "at_position":
        assert goal.spot is not None
        return distance(here, goal.spot) <= AT_RADIUS + slack

    there = layout.get(goal.anchor)
    if there is None:
        return False
    if goal.kind == "in_bowl":
        return distance(here, there) <= BOWL_RADIUS + slack
    if goal.kind == "near":
        return distance(here, there) <= NEAR_DISTANCE + slack

    # A direction: far enough along it, and more along it than sideways. That
    # makes a quarter-turn wedge, so "left of" and "behind" do not overlap.
    dx, dy = here[0] - there[0], here[1] - there[1]
    ux, uy = DIRECTIONS[goal.kind]
    along = dx * ux + dy * uy
    sideways = abs(dx * uy) + abs(dy * ux)
    return along >= MIN_GAP - slack and along - sideways >= -2 * slack


def mirrored(goal: Goal) -> Goal:
    """The same goal told from the other block's side: "A left of B" -> "B right of A"."""
    if goal.reference is None:
        return goal
    return Goal(MIRROR.get(goal.kind, goal.kind), goal.reference, goal.subject)


def same_goal(a: Goal, b: Goal) -> bool:
    """Do two goals mean the same thing, even if worded differently?"""
    if a.kind == b.kind == "at_position":
        assert a.spot is not None and b.spot is not None
        return a.subject == b.subject and distance(a.spot, b.spot) <= AT_RADIUS
    return a == b or mirrored(a) == b


# --------------------------------------------------------------------------- #
# Where could a block go?
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def grid() -> tuple[Spot, ...]:
    """Evenly spaced spots covering the work area."""
    nx = round((WORK_X[1] - WORK_X[0]) / GRID_STEP)
    ny = round((WORK_Y[1] - WORK_Y[0]) / GRID_STEP)
    return tuple(
        (round(WORK_X[0] + i * GRID_STEP, 4), round(WORK_Y[0] + j * GRID_STEP, 4))
        for i in range(nx + 1)
        for j in range(ny + 1)
    )


def is_free(spot: Spot, layout: Layout, subject: str, clearance: float = 0.05) -> bool:
    """Could ``subject`` be put down at ``spot`` without hitting anything?

    ``clearance`` is the smallest centre-to-centre distance to another block.
    The bowl is fine well inside or fully outside, but not on its rim.
    """
    for name, other in layout.items():
        if name == subject:
            continue
        gap = distance(spot, other)
        if name == BOWL:
            if BOWL_RADIUS - BLOCK_SIZE / 2 < gap < BOWL_RADIUS + BLOCK_SIZE:
                return False
        elif gap < clearance:
            return False
    return True
