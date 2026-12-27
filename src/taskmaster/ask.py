"""Decide whether to ask the person something, and which question is best.

WHEN to ask: only if more than one goal is still plausible.

WHAT to ask: think of the game "20 questions". A question is useful when you
cannot guess the answer in advance. If you are already 95% sure they will say
"yes", asking teaches you almost nothing. So for every question we could ask, we
work out how likely each answer is, and pick the question whose answer is the
hardest to predict. That unpredictability is called entropy, measured in bits; a
fair coin flip is 1 bit.

A question names at most two things, because a person should not have to read a
menu. "Neither" and "I don't know" are always allowed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from .goals import DIRECTIONS, Goal, mirrored, nice, same_goal
from .infer import Inference, RankedGoal

#: A goal is plausible if it is at least this fraction as likely as the best one.
PLAUSIBLE = 0.10
#: After this many "I don't know"s, stop asking and request a demonstration.
MAX_UNSURE = 2

#: The number of the chosen option (0 or 1), or one of the two words.
Answer = int | Literal["neither", "unsure"]
Policy = Literal["when_unsure", "always", "never"]


@dataclass(frozen=True)
class Option:
    """One thing a question offers: a specific goal, or a broader topic.

    A topic is "red compared to blue", which covers left of, near, and so on.
    """

    text: str
    goal: Goal | None = None
    topic: tuple[str, str] | None = None  # (subject, anchor)

    def covers(self, goal: Goal) -> bool:
        if self.goal is not None:
            return same_goal(goal, self.goal)
        return any((g.subject, g.anchor) == self.topic for g in (goal, mirrored(goal)))


@dataclass(frozen=True)
class Question:
    text: str
    options: tuple[Option, ...]  # one ("did you want this?") or two


@dataclass(frozen=True)
class Decision:
    """What to do next. The arm may move only when ``status`` is "clear"."""

    status: Literal["clear", "ask", "stuck"]
    goal: Goal | None = None
    question: Question | None = None
    reason: str = ""


class Dialogue:
    """A conversation that narrows an inference down to one goal.

    It is told answers; it never holds a reference to whoever gives them.
    """

    def __init__(self, inference: Inference, policy: Policy = "when_unsure") -> None:
        self.remaining: list[RankedGoal] = list(inference.ranked)
        self.policy = policy
        self.questions_asked = 0
        self._asked: set[Question] = set()
        self._current: Question | None = None
        self._confirmed: Goal | None = None
        self._doubt = policy == "always"  # True = even a lone goal must be confirmed
        self._unsure = 0

    def plausible(self) -> list[RankedGoal]:
        """The goals worth asking about, most likely first."""
        if not self.remaining or self.policy == "always":
            return self.remaining
        best = self.remaining[0].probability
        return [r for r in self.remaining if r.probability >= PLAUSIBLE * best]

    def decide(self) -> Decision:
        if self._confirmed is not None:
            return Decision("clear", goal=self._confirmed)
        if not self.remaining:
            return Decision("stuck", reason="No goal I know fits. Please show me again.")
        if self.policy == "never":
            return Decision("clear", goal=self.remaining[0].goal)
        plausible = self.plausible()
        if len(plausible) == 1 and not self._doubt:
            return Decision("clear", goal=plausible[0].goal)
        question = None
        if self._unsure < MAX_UNSURE:
            question = best_question(plausible, self.remaining, self._asked)
        if question is None:
            return Decision("stuck", reason="I am still not sure. Please show me once more.")
        self._current = question
        return Decision("ask", question=question)

    def answer(self, answer: Answer) -> None:
        """Narrow the goals using the reply to the question ``decide`` just returned."""
        question = self._current
        if question is None:
            raise ValueError("there is no open question to answer")
        if isinstance(answer, int) and not 0 <= answer < len(question.options):
            raise ValueError(f"answer {answer} is not one of the options")
        self._current = None
        self._asked.add(question)
        self.questions_asked += 1

        if answer == "unsure":
            self._unsure += 1  # nothing learned about the goal, so nothing is ruled out
            return
        if answer == "neither":
            keep = [r for r in self.remaining if not _covered(question, r.goal)]
            # Our favourites were wrong, so do not trust the leftovers blindly.
            self._doubt = True
        else:
            option = question.options[int(answer)]
            keep = [r for r in self.remaining if option.covers(r.goal)]
            self._confirmed = option.goal  # stays None for a topic
        total = sum(r.probability for r in keep)
        self.remaining = [RankedGoal(r.goal, r.probability / total) for r in keep]


def converse(dialogue: Dialogue, reply: Callable[[Question], Answer]) -> Decision:
    """Ask until the goal is clear or we are stuck. Never returns an open question."""
    while (decision := dialogue.decide()).status == "ask":
        assert decision.question is not None
        dialogue.answer(reply(decision.question))
    return decision


# --------------------------------------------------------------------------- #
# Choosing the question
# --------------------------------------------------------------------------- #


def best_question(
    plausible: Sequence[RankedGoal], remaining: Sequence[RankedGoal], asked: set[Question]
) -> Question | None:
    """The unasked question whose answer is hardest to predict, or None."""
    candidates = [q for q in _possible_questions(plausible) if q not in asked]
    # max() keeps the first of equals, and specific questions are listed first.
    return max(candidates, key=lambda q: surprise(q, remaining), default=None)


def surprise(question: Question, remaining: Sequence[RankedGoal]) -> float:
    """How unpredictable the answer is, in bits (entropy)."""
    chances = [sum(r.probability for r in remaining if o.covers(r.goal)) for o in question.options]
    chances.append(1 - sum(chances))  # "neither"
    return -sum(p * math.log2(p) for p in chances if p > 1e-12)


def _covered(question: Question, goal: Goal) -> bool:
    return any(option.covers(goal) for option in question.options)


def _possible_questions(plausible: Sequence[RankedGoal]) -> list[Question]:
    goals = [r.goal for r in plausible]
    if len(goals) == 1:
        return [Question(f"Did you want {_say(goals[0])}?", (Option(_say(goals[0]), goals[0]),))]
    questions = [_goal_question(a, b) for a, b in combinations(goals, 2)]
    topics = list(dict.fromkeys((g.subject, g.anchor) for g in goals))
    questions += [_topic_question(a, b) for a, b in combinations(topics, 2)]
    return questions


def _goal_question(a: Goal, b: Goal) -> Question:
    if a.kind == "near" and b.kind in DIRECTIONS:
        a, b = b, a  # "left of blue, or just close to it" reads better this way round
    second = _say(b)
    if a.subject == b.subject:
        second = second.removeprefix(nice(a.subject) + " ")
        if a.reference is not None and a.reference == b.reference:
            second = second.removesuffix(nice(b.reference)) + "it"
            if b.kind == "near":
                second = "just " + second
    return Question(
        f"Did you want {_say(a)}, or {second}?", (Option(_say(a), a), Option(_say(b), b))
    )


def _topic_question(a: tuple[str, str], b: tuple[str, str]) -> Question:
    options = tuple(Option(_say_topic(t), topic=t) for t in (a, b))
    return Question(f"What matters to you: {options[0].text}, or {options[1].text}?", options)


def _say(goal: Goal) -> str:
    """Nobody thinks in coordinates, so describe a spot the way a person would."""
    if goal.kind == "at_position":
        return f"{nice(goal.subject)} at that exact spot on the table"
    return str(goal)


def _say_topic(topic: tuple[str, str]) -> str:
    subject, anchor = nice(topic[0]), nice(topic[1])
    if anchor == "spot":
        return f"the exact spot {subject} is on"
    if anchor == "others":
        return f"the shape {subject} makes with the others"
    if anchor == "bowl":
        return f"{subject} being in the bowl"
    return f"where {subject} is compared to {anchor}"
