"""Test the learning of arrangements, with a SIMULATED teacher or with your own moves.

The teacher knows a shape and shows it. The learner (arrange.py) only sees the moves:
nothing in this file is ever imported by it. The shapes here are also the ruler that
says how far off a result is.

``triangle`` has no feature of its own in arrange.py. It is here to show where the
method stops, not to look good.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .act import ARM_CLEARANCE
from .arrange import Choice, free_spots, other_two, train
from .goals import WORK_X, WORK_Y, Layout, Spot
from .infer import Demonstration

SHAPES = ("line", "middle", "corner", "triangle")
LEARNERS = ("our model", "neural network", "copy last position")
#: A spot counts as right if it is at most this far from the shape, in metres.
CLOSE_ENOUGH = 0.02
#: The teacher's hand is not exact, and neither is the camera (each coordinate, metres).
HAND_NOISE, CAMERA_NOISE = 0.006, 0.005
#: The teacher aims at spots this close to the exact shape.
STILL_RIGHT = 0.007
#: How many moves each learner gets.
COUNTS = (1, 3, 5, 10, 40)
#: New tables, and unseen moves, on which every trained model is tried.
NEW_TABLES = 20
#: The same with real moves, of which there are fewer. The gate of ML3 is at GATE_MOVES.
REAL_COUNTS, GATE_MOVES = (1, 2, 3, 5, 10), 10
MOVER, OTHERS = "red_cube", ("green_cube", "blue_cube")

Score = Callable[[np.ndarray, Spot, Spot], np.ndarray]


def off_by(shape: str, spots: np.ndarray, a: Spot, b: Spot) -> np.ndarray:
    """How far each spot is from making the shape with ``a`` and ``b``, in metres."""
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b_ - a_))
    along = (b_ - a_) / length
    across = np.array([-along[1], along[0]])
    if shape == "line":
        # The outer two make the line, and the error is that of the one between them.
        to_a = np.linalg.norm(spots - a_, axis=1)
        to_b = np.linalg.norm(spots - b_, axis=1)
        twice_area = length * np.abs((spots - a_) @ across)
        return twice_area / np.maximum(np.maximum(to_a, to_b), length)
    if shape == "middle":
        return np.linalg.norm(spots - (a_ + b_) / 2, axis=1)
    if shape == "corner":
        return np.minimum(np.abs((spots - a_) @ along), np.abs((spots - b_) @ along))
    if shape == "triangle":  # all three sides equally long
        height = across * length * np.sqrt(3) / 2
        tips = [(a_ + b_) / 2 + height, (a_ + b_) / 2 - height]
        return np.min([np.linalg.norm(spots - tip, axis=1) for tip in tips], axis=0)
    raise ValueError(f"unknown shape {shape!r}")


def _somewhere(rng: np.random.Generator) -> Spot:
    return float(rng.uniform(*WORK_X)), float(rng.uniform(*WORK_Y))


def new_table(shape: str, rng: np.random.Generator) -> dict[str, Spot]:
    """Three things at random, where the shape is not there yet but is possible."""
    while True:
        a, b, start = (_somewhere(rng) for _ in range(3))
        apart = min(np.hypot(p[0] - q[0], p[1] - q[1]) for p, q in ((a, b), (a, start), (b, start)))
        if apart < ARM_CLEARANCE or off_by(shape, np.array([start]), a, b)[0] <= 0.03:
            continue
        if (off_by(shape, free_spots(a, b, ARM_CLEARANCE), a, b) < STILL_RIGHT).any():
            return {MOVER: start, OTHERS[0]: a, OTHERS[1]: b}


def seen_by_camera(layout: Layout, rng: np.random.Generator) -> dict[str, Spot]:
    return {
        name: (float(x + rng.normal(0, CAMERA_NOISE)), float(y + rng.normal(0, CAMERA_NOISE)))
        for name, (x, y) in layout.items()
    }


def show_once(shape: str, rng: np.random.Generator) -> Demonstration:
    """The teacher puts the mover on any spot that makes the shape, all equally likely.

    If camera noise makes a second thing seem to move, they show it again: the real
    recorder (show.py) does not save such a move either.
    """
    while True:
        demo = _show(shape, rng)
        if len(demo.moved()) == 1:
            return demo


def _show(shape: str, rng: np.random.Generator) -> Demonstration:
    before = new_table(shape, rng)
    a, b = other_two(before, MOVER)
    spots = free_spots(a, b, ARM_CLEARANCE)
    right = spots[off_by(shape, spots, a, b) < STILL_RIGHT]
    x, y = right[rng.integers(len(right))] + rng.normal(0, HAND_NOISE, 2)
    after = {**before, MOVER: (float(x), float(y))}
    return Demonstration(seen_by_camera(before, rng), seen_by_camera(after, rng))


# --- the learners that ours is compared with ------------------------------------------- #


def copy_last(demos: Sequence[Demonstration]) -> Score:
    last = np.array(demos[-1].after[demos[-1].moved()[0]])
    return lambda spots, a, b: -np.linalg.norm(spots - last, axis=1)


def our_model(demos: Sequence[Demonstration]) -> Score:
    return train(demos).scores


def small_network(demos: Sequence[Demonstration], rng: np.random.Generator) -> Score:
    """The same idea with a neural network that has to find its own features.

    It gets the position compared to each of the other two, and has two hidden layers of
    32. It sees every move twice, with the other two swapped, so the order means nothing.
    """
    size, steps, batch, rate = 32, 500, 16, 0.01
    caution = 0.003  # chosen on practice moves, for the most right spots, like CAUTION

    def inputs(spots: np.ndarray, a: Spot, b: Spot) -> np.ndarray:
        return 6 * np.hstack([spots - np.asarray(a), spots - np.asarray(b)])

    examples = []
    for choice in map(Choice.of, demos):
        for a, b in ((choice.a, choice.b), (choice.b, choice.a)):
            wrong = 1 + rng.choice(len(choice.spots) - 1, 150)
            examples.append(inputs(choice.spots[[0, *wrong]], a, b))
    data = np.stack(examples)

    net = [
        rng.normal(0, 0.6, (4, size)),
        rng.normal(0, 1.0, size),
        rng.normal(0, 0.25, (size, size)),
        np.zeros(size),
        rng.normal(0, 0.1, size),
    ]
    speed, spread = [np.zeros_like(p) for p in net], [np.zeros_like(p) for p in net]
    for step in range(1, steps + 1):
        x = data[rng.choice(len(data), min(batch, len(data)), replace=False)]
        first = np.tanh(x @ net[0] + net[1])
        second = np.tanh(first @ net[2] + net[3])
        scores = second @ net[4]
        chance = np.exp(scores - scores.max(axis=1, keepdims=True))
        error = chance / chance.sum(axis=1, keepdims=True)
        error[:, 0] -= 1  # row 0 is the spot that was chosen
        error /= len(x)
        back2 = error[..., None] * net[4] * (1 - second**2)
        back1 = (back2 @ net[2].T) * (1 - first**2)
        slopes = [
            np.tensordot(x, back1, ((0, 1), (0, 1))),
            back1.sum(axis=(0, 1)),
            np.tensordot(first, back2, ((0, 1), (0, 1))),
            back2.sum(axis=(0, 1)),
            np.tensordot(error, second, ((0, 1), (0, 1))),
        ]
        for i, slope in enumerate(slopes):  # the "Adam" recipe for taking a step
            slope = slope + caution * net[i]
            speed[i] = 0.9 * speed[i] + 0.1 * slope
            spread[i] = 0.999 * spread[i] + 0.001 * slope**2
            pace = np.sqrt(spread[i] / (1 - 0.999**step)) + 1e-8
            net[i] = net[i] - rate * speed[i] / (1 - 0.9**step) / pace

    def one_way(spots: np.ndarray, a: Spot, b: Spot) -> np.ndarray:
        hidden = np.tanh(inputs(spots, a, b) @ net[0] + net[1])
        return np.tanh(hidden @ net[2] + net[3]) @ net[4]

    return lambda spots, a, b: (one_way(spots, a, b) + one_way(spots, b, a)) / 2


# --- the experiment ---------------------------------------------------------------------- #


def times_chance(score: Score, demo: Demonstration) -> float:
    """See ``Arrangement.times_chance``. This one works for any learner."""
    choice = Choice.of(demo)
    scores = score(choice.spots, choice.a, choice.b)
    chance = np.exp(scores - scores.max())
    return float(chance[0] / chance.sum() * len(chance))


def learning_trial(job: tuple[str, int]) -> dict[str, Any]:
    """One simulated teacher shows one shape. Every learner sees the same moves and is
    tried on the same new tables. Positions always come with camera noise, but the ruler
    measures the true table."""
    shape, seed = job
    rng = np.random.default_rng([7, SHAPES.index(shape), seed])
    demos = [show_once(shape, rng) for _ in range(max(COUNTS))]
    unseen = [show_once(shape, rng) for _ in range(NEW_TABLES)]
    tables = [new_table(shape, rng) for _ in range(NEW_TABLES)]
    pictures = [seen_by_camera(table, rng) for table in tables]

    results = []
    for count in COUNTS:
        learned: dict[str, Score] = {
            "our model": our_model(demos[:count]),
            "neural network": small_network(
                demos[:count], np.random.default_rng([8, SHAPES.index(shape), seed, count])
            ),
            "copy last position": copy_last(demos[:count]),
        }
        for learner, score in learned.items():
            misses = []
            for table, picture in zip(tables, pictures, strict=True):
                a, b = other_two(picture, MOVER)
                spots = free_spots(a, b, ARM_CLEARANCE)
                best = spots[[np.argmax(score(spots, a, b))]]
                misses.append(float(off_by(shape, best, *other_two(table, MOVER))[0]))
            result = {
                "learner": learner,
                "moves": count,
                "off_by_mm": [round(1000 * m, 2) for m in misses],
            }
            if learner != "copy last position":  # which has no idea of probability
                result["times_chance"] = [float(f"{times_chance(score, d):.4g}") for d in unseen]
            results.append(result)
    return {"shape": shape, "seed": seed, "results": results}


def real_trial(job: tuple[str, int, Sequence[Demonstration], Sequence[Demonstration]]) -> Any:
    """Train on some of a person's real moves, and try every learner on their test moves.

    Draw 0 takes the moves in the order they were recorded, and is the one the gate looks
    at. Every other draw is a random pick of the training moves, to show how much depends
    on which moves they happen to be.

    Each test move gives one table: the learner sees the two things that stayed, and says
    where the third should go. The ruler uses the positions the camera saw, as nobody
    knows the true ones.
    """
    shape, draw, shown, tests = job
    results = []
    for count in [n for n in REAL_COUNTS if n <= len(shown)]:
        rng = np.random.default_rng([9, SHAPES.index(shape), draw, count])
        picked = range(count) if draw == 0 else rng.choice(len(shown), count, replace=False)
        demos = [shown[i] for i in picked]
        learned: dict[str, Score] = {
            "our model": our_model(demos),
            "neural network": small_network(demos, rng),
            "copy last position": copy_last(demos),
        }
        for learner, score in learned.items():
            misses = []
            for test in tests:
                a, b = other_two(test.after, test.moved()[0])
                spots = free_spots(a, b, ARM_CLEARANCE)
                best = spots[[np.argmax(score(spots, a, b))]]
                misses.append(float(off_by(shape, best, a, b)[0]))
            result = {
                "learner": learner,
                "moves": count,
                "off_by_mm": [round(1000 * m, 2) for m in misses],
            }
            if learner != "copy last position":
                result["times_chance"] = [float(f"{times_chance(score, d):.4g}") for d in tests]
            results.append(result)
    return {
        "shape": shape,
        "draw": draw,
        "training_moves": len(shown),
        "test_moves": len(tests),
        "results": results,
    }
