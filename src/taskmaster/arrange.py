"""Learn an arrangement ("in a line") from a few moves. This is the machine learning.

The method is maximum-entropy inverse reinforcement learning with a single step, also
known as softmax regression or conditional logit:

1. DESCRIBE every free spot on the table with a few numbers, the *features*: is it on
   the line through the other two things, how far is it from them, and so on.
2. SCORE a spot: weight 1 x feature 1 + weight 2 x feature 2 + ...
3. Turn scores into PROBABILITIES: each spot gets e^score, divided by the total.
4. TRAIN: find the weights that make the spots the person chose as probable as
   possible. Every spot they did NOT choose is a counter-example, so one move teaches
   something about more than a thousand spots.

Only step 1 is written by hand. Nobody tells it which features matter for "in a line".
The other side of that coin: it can only learn what the features can describe.

The two things that stay put are never told apart, so it can learn "in a line with the
others" but not "left of blue". The goals in goals.py do that.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .goals import BLOCK_SIZE, BOWL, WORK_X, WORK_Y, Layout, Spot
from .infer import Demonstration

#: Spacing of the spots that are compared, in metres.
STEP = 0.01
#: A person can put two things this close together, middle to middle.
HAND_CLEARANCE = BLOCK_SIZE + 0.01
#: Pulls every weight towards zero (= "this feature does not matter"), so that a handful
#: of moves cannot make the model wildly sure of itself. Chosen on simulated practice
#: moves (see PROGRESS.md): with 0.02 and up to 3 moves it did worse than guessing.
CAUTION = 0.3

#: The arm only goes to a spot that is this many times more probable than a blind guess.
#: Otherwise there is no room for the arrangement, and the best spot left would not be it.
#: Chosen on training moves and simulated ones (see PROGRESS.md), never on test moves.
ENOUGH = 3.0

MODEL_FILE = Path("results/arrangements/model.json")

#: The features, in the order in which ``describe`` returns them.
FEATURES = (
    "on the line, within 1 cm",
    "on the line, within 2 cm",
    "on the line, within 4 cm",
    "in the middle, within 2 cm",
    "in the middle, within 5 cm",
    "at a right angle, within 1 cm",
    "at a right angle, within 2 cm",
    "at a right angle, within 4 cm",
    "distance to the nearest",
    "distance to the nearest, squared",
    "nearer to one than to the other",
    "between the two",
    "towards the far side",
    "towards the robot's left",
)


def describe(spots: np.ndarray, a: Spot, b: Spot) -> np.ndarray:
    """The features of each spot, given where the other two things are. One row per spot."""
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    length = max(float(np.linalg.norm(b_ - a_)), 1e-6)
    along = (b_ - a_) / length
    from_a, from_b = spots - a_, spots - b_
    off_line = np.abs(along[0] * from_a[:, 1] - along[1] * from_a[:, 0])
    off_middle = np.linalg.norm(spots - (a_ + b_) / 2, axis=1)
    # A right angle at ``a`` or at ``b``: straight up or down from one end of the line.
    off_corner = np.minimum(np.abs(from_a @ along), np.abs(from_b @ along))
    to_a, to_b = np.linalg.norm(from_a, axis=1), np.linalg.norm(from_b, axis=1)
    nearest = np.minimum(to_a, to_b)
    share = (from_a @ along) / length  # 0 beside a, 1 beside b

    def close(distance: np.ndarray, within: float) -> np.ndarray:
        """1 when exactly there, falling to 0 further away than ``within``."""
        return np.exp(-((distance / within) ** 2))

    # The factors bring all features to a similar size, roughly 0 to 1.
    columns = [
        *(close(off_line, w) for w in (0.01, 0.02, 0.04)),
        *(close(off_middle, w) for w in (0.02, 0.05)),
        *(close(off_corner, w) for w in (0.01, 0.02, 0.04)),
        5 * nearest,
        (5 * nearest) ** 2,
        5 * np.abs(to_a - to_b),
        ((share > 0) & (share < 1)).astype(float),
        3 * (from_a[:, 0] + from_b[:, 0]),
        3 * (from_a[:, 1] + from_b[:, 1]),
    ]
    return np.stack(columns, axis=1)


def _table() -> np.ndarray:
    xs = np.arange(WORK_X[0], WORK_X[1] + STEP / 2, STEP)
    ys = np.arange(WORK_Y[0], WORK_Y[1] + STEP / 2, STEP)
    return np.array([(x, y) for x in xs for y in ys])


TABLE = _table()


def free_spots(a: Spot, b: Spot, clearance: float = HAND_CLEARANCE) -> np.ndarray:
    """Every spot where a thing fits without touching the other two."""
    room = [np.linalg.norm(TABLE - np.asarray(other), axis=1) >= clearance for other in (a, b)]
    return TABLE[room[0] & room[1]]


def other_two(layout: Layout, subject: str) -> tuple[Spot, Spot]:
    others = [spot for name, spot in layout.items() if name not in (subject, BOWL)]
    if len(others) != 2:
        raise ValueError(f"an arrangement needs three things, but there are {len(others) + 1}")
    return others[0], others[1]


@dataclass(frozen=True)
class Choice:
    """One move, as the model sees it: the chosen spot (row 0) and all free ones."""

    spots: np.ndarray
    a: Spot
    b: Spot

    @classmethod
    def of(cls, demo: Demonstration) -> Choice:
        moved = demo.moved()
        if len(moved) != 1:
            raise ValueError(f"exactly one thing must move, not {len(moved)}")
        a, b = other_two(demo.after, moved[0])
        return cls(np.vstack([demo.after[moved[0]], free_spots(a, b)]), a, b)


@dataclass(frozen=True)
class Arrangement:
    """What was learned: one weight per feature."""

    weights: tuple[float, ...]
    moves: int  # how many moves it learned from

    def scores(self, spots: np.ndarray, a: Spot, b: Spot) -> np.ndarray:
        return describe(spots, a, b) @ np.array(self.weights)

    def best_spots(self, layout: Layout, subject: str, clearance: float) -> list[Spot]:
        """Every free spot for ``subject``, the best one first."""
        a, b = other_two(layout, subject)
        spots = free_spots(a, b, clearance)
        order = np.argsort(-self.scores(spots, a, b), kind="stable")
        return [(float(x), float(y)) for x, y in spots[order]]

    def times_chance(self, demo: Demonstration) -> float:
        """How much more probable the chosen spot was than under blind guessing.

        1 means that the model knows nothing about this move, below 1 that it is misled.
        """
        choice = Choice.of(demo)
        scores = self.scores(choice.spots, choice.a, choice.b)
        return float(np.exp(scores[0] - _log_total(scores)) * len(scores))

    def explains(self, demo: Demonstration) -> float:
        """The score of this arrangement in infer.py. 0 = it is no reason for this move.

        The landing must be more probable than a blind guess, and the move must have made
        things better: nobody moves a thing to where the arrangement fits less.
        """
        (subject,) = demo.moved()
        stayed = {**demo.after, subject: demo.before[subject]}
        now = self.times_chance(demo)
        return now if now > max(1.0, self._chances(stayed, subject)[0]) else 0.0

    def right_spots(self, layout: Layout, subject: str, clearance: float) -> list[Spot]:
        """The spots that make the arrangement, the best first. Empty if there is no room."""
        spots = self.best_spots(layout, subject, clearance)
        chances = self._chances(layout, subject, spots)[1:]
        return [spot for spot, chance in zip(spots, chances, strict=True) if chance >= ENOUGH]

    def already_there(self, layout: Layout, subject: str, clearance: float) -> bool:
        """Is ``subject`` about as well placed as it could be (at least half as probable)?"""
        spots = self.right_spots(layout, subject, clearance)[:1]
        here, *best = self._chances(layout, subject, spots)
        return bool(best) and here >= max(ENOUGH, best[0] / 2)

    def _chances(self, layout: Layout, subject: str, spots: Sequence[Spot] = ()) -> list[float]:
        """Times chance of where ``subject`` is now, and then of each of ``spots``."""
        a, b = other_two(layout, subject)
        everywhere = self.scores(free_spots(a, b), a, b)
        wanted = self.scores(np.array([layout[subject], *spots]), a, b)
        chances = np.exp(wanted - _log_total(everywhere)) * len(everywhere)
        return [float(chance) for chance in chances]


def _log_total(scores: np.ndarray) -> float:
    """log(e^s1 + e^s2 + ...), without the overflow that large scores would cause."""
    top = scores.max()
    return float(top + np.log(np.exp(scores - top).sum()))


def train(demos: Sequence[Demonstration]) -> Arrangement:
    """Find the weights that make the chosen spots as probable as possible.

    The problem has exactly one best answer (it is convex) and the search has no
    randomness in it, so the same moves always give the same weights.
    """
    if not demos:
        raise ValueError("there is nothing to learn from: no moves were recorded")
    choices = [Choice.of(demo) for demo in demos]
    tables = [describe(c.spots, c.a, c.b) for c in choices]

    def surprise(weights: np.ndarray) -> tuple[float, np.ndarray]:
        """How improbable the choices were, and which way to change the weights."""
        total = CAUTION * float(weights @ weights)
        slope = 2 * CAUTION * weights
        for features in tables:
            scores = features @ weights
            log_total = _log_total(scores)
            total += log_total - scores[0]
            expected = np.exp(scores - log_total) @ features  # the average, says the model
            slope = slope + expected - features[0]  # minus what the person really chose
        return total, slope

    start = np.zeros(len(FEATURES))  # every spot equally likely
    found = minimize(surprise, start, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return Arrangement(tuple(float(w) for w in found.x), len(demos))


def save_models(models: Mapping[str, Arrangement], path: Path = MODEL_FILE) -> None:
    """Write the weights with the name of their feature, so that a person can read them."""
    readable = {
        name: {
            "moves": model.moves,
            "weights": dict(zip(FEATURES, (round(w, 4) for w in model.weights), strict=True)),
        }
        for name, model in models.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(readable, indent=2) + "\n")


def load_models(path: Path = MODEL_FILE) -> dict[str, Arrangement]:
    if not path.exists():
        return {}
    models = {}
    for name, saved in json.loads(path.read_text()).items():
        if set(saved["weights"]) != set(FEATURES):
            raise ValueError(f"{path} was made with other features. Run: taskmaster learn")
        models[name] = Arrangement(tuple(saved["weights"][f] for f in FEATURES), saved["moves"])
    return models
