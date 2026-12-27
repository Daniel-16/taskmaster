"""Demonstrations -> a ranked list of the goals that fit them.

It works in three steps, like a detective:

1. LIST the suspects: every goal we know about, for every block that moved.
2. RULE OUT any goal that does not fit a demonstration. A goal fits when it is
   true afterwards and was not already true before. (If red was already left of
   blue, "put red left of blue" does not explain why the person moved it.)
3. RANK the rest by how surprising the evidence would be. Say red lands in the
   bowl, which covers 1/10 of the table. If the person wanted "in the bowl", red
   HAD to land there. If they wanted "left of blue", which allows 1/3 of the
   table, landing in the bowl would be a coincidence. So a goal gains
   1 / (share of the table it allows) for each demonstration it explains.

Step 3 is Bayes' rule with every goal equally likely at the start. Psychologists
call it the "size principle".

The seven goals in goals.py are rules, and nothing about them is learned. Arrangements that
the person taught ("in a line") can join the suspects. For those, a trained model
(arrange.py) says how much more probable the landing is than a blind guess. That is the same
number as 1 / (share allowed), so both kinds of goal compete on equal terms.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .goals import (
    ARRANGEMENT,
    AT_RADIUS,
    BOWL,
    DIRECTIONS,
    Goal,
    Layout,
    Spot,
    distance,
    grid,
    is_free,
    mirrored,
    nice,
    same_goal,
    satisfied,
)

#: A block that shifted less than this did not really move; it is camera noise.
MOVED = 0.02
#: How forgiving to be at a goal's boundary, because positions are measured. If each
#: coordinate is off by about 5 mm, the gap between two blocks is off by about 7 mm
#: (errors add up). Three times that is about 2 cm, which covers nearly all cases.
SLACK = 0.02


@dataclass(frozen=True)
class Demonstration:
    """The table before and after the person did something. Nothing else."""

    before: Layout
    after: Layout

    def moved(self) -> list[str]:
        """Blocks that moved, the furthest first."""
        shift = {
            name: distance(self.before[name], self.after[name])
            for name in self.before
            if name in self.after and name != BOWL
        }
        return sorted((n for n in shift if shift[n] > MOVED), key=lambda n: -shift[n])


@dataclass(frozen=True)
class RankedGoal:
    goal: Goal
    probability: float  # how likely, given the demonstrations; the list sums to 1


@dataclass(frozen=True)
class Inference:
    ranked: tuple[RankedGoal, ...]  # most likely first; empty if nothing fits
    notes: tuple[str, ...] = ()  # anything the person should be told

    @property
    def goals(self) -> list[Goal]:
        return [r.goal for r in self.ranked]


class Learned(Protocol):
    """A learned arrangement, as far as this file is concerned."""

    def explains(self, demo: Demonstration) -> float:
        """How many times more probable than by chance the landing is. 0 = does not fit."""
        ...


def infer(
    demonstrations: Sequence[Demonstration], learned: Mapping[str, Learned] | None = None
) -> Inference:
    """Every goal that fits all the demonstrations, most likely first.

    ``learned`` holds the arrangements that the person taught, by name.
    """
    useful, notes = [], []
    for number, demo in enumerate(demonstrations, 1):
        moved = demo.moved()
        lost = sorted(set(demo.before) ^ set(demo.after))
        if lost:
            names = " and ".join(nice(n) for n in lost)
            notes.append(f"Demonstration {number}: I saw {names} in only one of the two pictures.")
        if lost and not moved:
            continue  # we cannot tell; saying "nothing moved" would be wrong
        if not moved:
            notes.append(f"Demonstration {number}: nothing moved, so it taught me nothing.")
            continue
        if len(moved) > 1:
            names = " and ".join(nice(n) for n in moved)
            notes.append(f"Demonstration {number}: {names} moved, but I learn one goal at a time.")
        useful.append(demo)
    if not useful:
        return Inference((), tuple(notes))

    scores = [
        (goal, _score(goal, useful))
        for goal in _candidates(useful)
        if all(fits(goal, demo) for demo in useful)
    ]
    scores += _arrangements(useful, learned or {})
    if not scores:
        notes.append("No single goal I know explains every demonstration.")
    total = sum(score for _, score in scores)
    ranked = [RankedGoal(goal, score / total) for goal, score in scores]
    ranked.sort(key=lambda r: -r.probability)
    return Inference(tuple(ranked), tuple(notes))


def _candidates(demos: Sequence[Demonstration]) -> list[Goal]:
    """Step 1: every goal that could be about a block that moved."""
    out: list[Goal] = []
    # dict.fromkeys = "unique, but keep the order", so results never shuffle.
    for subject in dict.fromkeys(name for demo in demos for name in demo.moved()):
        landed = [demo.after[subject] for demo in demos if subject in demo.moved()]
        goals = [Goal("at_position", subject, spot=_average(landed))]
        for other in demos[0].after:
            if other == BOWL:
                goals.append(Goal("in_bowl", subject))
            elif other != subject:
                goals += [Goal(kind, subject, other) for kind in (*DIRECTIONS, "near")]
        # "Red left of blue" and "blue right of red" are one goal; keep the first.
        out += [g for g in goals if not any(same_goal(g, seen) for seen in out)]
    return out


def _arrangements(
    demos: Sequence[Demonstration], learned: Mapping[str, Learned]
) -> list[tuple[Goal, float]]:
    """The learned arrangements that explain every demonstration, with their scores.

    They are about one thing that joins two others, so nothing else may have moved.
    """
    subject = demos[0].moved()[0]
    for demo in demos:
        if demo.moved() != [subject] or len(set(demo.after) - {BOWL}) != 3:
            return []
    scores = [
        (Goal(ARRANGEMENT, subject, shape=name), math.prod(model.explains(d) for d in demos))
        for name, model in learned.items()
    ]
    return [(goal, score) for goal, score in scores if score > 0]


def fits(goal: Goal, demo: Demonstration) -> bool:
    """Step 2: could this goal be the reason for this demonstration?"""
    moved = demo.moved()
    # The spot is an average of the landings, which already evens out the noise.
    slack = 0.0 if goal.kind == "at_position" else SLACK
    return (
        (goal.subject in moved or goal.reference in moved)
        and satisfied(goal, demo.after, slack=slack)
        # Only "clearly already true" counts against it, hence the strict slack.
        and not satisfied(goal, demo.before, slack=-SLACK)
    )


def _score(goal: Goal, demos: Sequence[Demonstration]) -> float:
    """Step 3: multiply up 1 / (share of the table allowed), once per demonstration."""
    score = 1.0
    for index, demo in enumerate(demos):
        if goal.kind == "at_position" and index == 0:
            # We took the spot FROM the first demonstration, so of course it
            # matches. It earns nothing until a second one lands there too.
            continue
        score /= allowed_share(goal, demo)
    return score


def allowed_share(goal: Goal, demo: Demonstration) -> float:
    """Of all the free places the block could have gone, what share satisfies the goal?"""
    if goal.subject not in demo.moved():
        goal = mirrored(goal)  # the other block moved: look at it from that side
    # Two landings can each be within 3 cm of one spot and yet 6 cm apart, so that
    # wider circle is what "landed at the same spot again" really allows.
    slack = AT_RADIUS if goal.kind == "at_position" else 0.0
    free = [spot for spot in grid() if is_free(spot, demo.after, goal.subject)]
    allowed = sum(satisfied(goal, {**demo.after, goal.subject: spot}, slack) for spot in free)
    return max(allowed, 1) / max(len(free), 1)


def _average(spots: Sequence[Spot]) -> Spot:
    return (sum(x for x, _ in spots) / len(spots), sum(y for _, y in spots) / len(spots))
