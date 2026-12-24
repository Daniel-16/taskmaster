"""Everyday objects instead of coloured cubes: shown once, then told apart.

The objects are drawings. This does not show that real ones work.
"""

from itertools import permutations

import cv2
import numpy as np
import pytest
from test_phase4_camera import VIEW, picture
from test_watch import FRAME_TIME, PretendWebcam, says

from taskmaster import act
from taskmaster.arm_window import ArmWindow
from taskmaster.goals import Goal, distance, satisfied
from taskmaster.synthetic import View
from taskmaster.things import Things, colour_name
from taskmaster.watch import Lesson

#: name -> (radius, height, colour in blue-green-red, colour of its stripes or None)
OBJECTS = {
    "lemon": (0.025, 0.05, (40, 210, 235), None),
    "cap": (0.016, 0.015, (35, 32, 30), None),
    "matchbox": (0.024, 0.035, (45, 40, 190), (170, 90, 40)),
    "eraser": (0.018, 0.012, (238, 240, 240), None),
    "mug": (0.035, 0.08, (165, 85, 30), None),
    "tomato": (0.026, 0.045, (45, 40, 195), None),
}
HIGH = View(tilt=75, side=8, distance=1.25, zoom=0.9)


def ring(spot, radius, z):
    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    return [(spot[0] + radius * np.cos(a), spot[1] + radius * np.sin(a), z) for a in angles]


def photo(layout, view=VIEW, light=1.0, seed=0):
    """A picture of round things standing on the table, with soft shadows."""
    image = picture({}, view).astype(np.float32)
    camera = view.camera()
    shadow = np.ones(image.shape[:2], np.float32)
    for name, spot in layout.items():
        radius, height, *_ = OBJECTS[name]
        shifted = (spot[0] + 0.5 * height, spot[1] + 0.4 * height)
        points = camera.to_pixels(ring(spot, radius, 0) + ring(shifted, radius, 0))
        cv2.fillConvexPoly(shadow, cv2.convexHull(points.round().astype(np.int32)), 0.68)
    image *= cv2.GaussianBlur(shadow, (0, 0), 4)[..., None]

    eye = -camera.rotation.T @ camera.translation
    for name in sorted(layout, key=lambda n: -np.hypot(*(np.array(layout[n]) - eye[:2]))):
        radius, height, colour, stripes = OBJECTS[name]
        spot, layers = layout[name], 6
        for i in range(layers):
            low, high = i * height / layers, (i + 1) * height / layers
            points = camera.to_pixels(ring(spot, radius, low) + ring(spot, radius, high))
            paint = stripes if stripes and i % 2 else colour
            hull = cv2.convexHull(points.round().astype(np.int32))
            cv2.fillConvexPoly(image, hull, [0.75 * c for c in paint])
        top = camera.to_pixels(ring(spot, radius, height)).round().astype(np.int32)
        cv2.fillConvexPoly(image, top, colour)
    image = cv2.GaussianBlur(image, (0, 0), 0.8) * light
    image += np.random.default_rng(seed).normal(0, 3, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def taught(names, view=VIEW):
    """Things that has been shown an empty table and then each object."""
    things, table = Things(), {}
    assert things.remember_empty_table(photo({}, view))
    for number, name in enumerate(names):
        table[name] = (0.42 + 0.06 * number, -0.18 + 0.15 * number)
        assert things.learn(photo(table, view, seed=number)), things.trouble
    return things, dict(zip(things.names, names, strict=True))


# --- telling them apart ------------------------------------------------------------- #

SPOTS = [(0.38, -0.22), (0.55, 0.02), (0.44, 0.24)]


@pytest.mark.parametrize("view", [VIEW, HIGH], ids=["slanted", "from above"])
@pytest.mark.parametrize("names", [("lemon", "cap", "matchbox"), ("eraser", "mug", "tomato")])
def test_three_things_are_told_apart_wherever_they_go(names, view):
    things, real = taught(names, view)
    for number, spots in enumerate(permutations(SPOTS)):
        table = dict(zip(names, spots, strict=True))
        light = (0.75, 1.0, 1.15)[number % 3]  # the webcam adjusts its brightness
        seen = things.see(photo(table, view, light, seed=number))
        assert set(seen.layout) == set(real), seen.problems
        for name, spot in seen.layout.items():
            assert distance(spot, table[real[name]]) < 0.015, (name, spot, table[real[name]])


def test_two_similar_things_are_refused_with_a_reason():
    things, _ = taught(["tomato"])
    table = {"tomato": (0.42, -0.18)}
    OBJECTS["other tomato"] = OBJECTS["tomato"]
    assert not things.learn(photo({**table, "other tomato": (0.5, 0.1)}))
    assert "too much like" in things.trouble
    assert len(things.names) == 1


def test_a_missing_thing_is_named():
    things, real = taught(["lemon", "cap", "matchbox"])
    seen = things.see(photo({"lemon": SPOTS[0], "matchbox": SPOTS[1]}))
    hidden = next(name for name, thing in real.items() if thing == "cap")
    assert set(seen.layout) == set(real) - {hidden}
    assert seen.problems == [f"I cannot see the {hidden} thing. Leave a gap between them."]


def test_an_empty_table_shows_nothing_even_when_the_light_changes():
    things, _ = taught(["lemon", "cap", "matchbox"])
    for light in (0.7, 1.0, 1.2):
        assert things.see(photo({}, light=light, seed=9)).layout == {}


def test_a_moved_camera_is_noticed():
    things, _ = taught(["lemon", "cap", "matchbox"])
    moved = View(VIEW.tilt, VIEW.side + 5, VIEW.distance, VIEW.zoom)
    seen = things.see(photo({}, moved))
    assert seen.camera is None and "camera has moved" in seen.problems[0]


@pytest.mark.parametrize(
    "colour, name",
    [
        ((40, 210, 235), "yellow"),
        ((35, 32, 30), "black"),
        ((235, 236, 236), "white"),
        ((45, 40, 190), "red"),
        ((165, 85, 30), "blue"),
        ((60, 150, 45), "green"),
        ((30, 130, 235), "orange"),
        ((45, 75, 110), "brown"),
        ((125, 125, 125), "grey"),
        ((178, 139, 66), "blue"),  # these three were measured in a photo of real bottle caps
        ((115, 171, 112), "green"),
        ((65, 69, 228), "red"),
    ],
)
def test_things_are_called_by_their_colour(colour, name):
    assert colour_name(np.array(colour)) == name


# --- the whole thing: any three objects, hands only ------------------------------------ #


def still(layout, seconds=2.4):
    return [photo(layout)] * round(seconds / FRAME_TIME)


def test_the_robot_copies_what_is_done_with_a_lemon_a_cap_and_a_matchbox():
    first = {"lemon": (0.40, -0.20), "cap": (0.58, -0.12), "matchbox": (0.50, -0.02)}
    after = {**first, "lemon": (0.50, 0.12)}  # to the robot's left of the matchbox
    mixed = {"lemon": (0.45, -0.22), "cap": (0.40, 0.05), "matchbox": (0.55, -0.05)}
    cam = PretendWebcam(
        [
            still({}),
            still({k: first[k] for k in ["lemon"]}),
            still({k: first[k] for k in ["lemon", "cap"]}),
            still(first, 5.0),
            still(after),
            still(mixed, 4.0),
        ]
    )
    pressed = [ord(" ")]  # "the table is empty": the only key besides answers
    cam.key = lambda: pressed.pop() if pressed else 255

    things, did, said = Things(), [], []
    arm = ArmWindow(cam.read, cam.show, cam.key, colours=things.colours, window=False)

    def perform(layout, goal):
        outcome = arm.perform(layout, goal)
        did.append((goal, layout, arm.layout(), outcome))
        return outcome

    lesson = Lesson(cam.read, cam.show, cam.key, perform, said.append, cam.clock, things=things)
    lesson.ask = lambda question: says(Goal("left_of", "yellow", things.names[2]))(question)
    with pytest.raises(KeyboardInterrupt):
        lesson.run()
    assert things.names[:2] == ["yellow", "black"], said
    assert len(did) == 2, said
    goal, _, result, outcome = did[0]
    assert (goal.kind, goal.subject) == ("at_position", "yellow")
    assert distance(result["yellow"], after["lemon"]) < 0.03
    goal, before, result, outcome = did[1]
    assert goal == Goal("left_of", "yellow", things.names[2])
    assert not satisfied(goal, before) and satisfied(goal, result)


def test_the_simulated_cubes_get_the_colours_of_your_things_and_answers_use_their_names():
    looks = {"yellow": (1.0, 0.8, 0.1), "black": (0.1, 0.1, 0.1), "red": (0.8, 0.1, 0.1)}
    arm = ArmWindow(None, None, None, colours=lambda: looks, window=False)
    layout = {"yellow": (0.40, -0.20), "black": (0.58, -0.12), "red": (0.50, 0.02)}
    outcome = arm.perform(layout, Goal("left_of", "red", "black"))
    assert outcome.status == "already_done" and outcome.reason.startswith("red left of black")
    model = arm.robot.model
    assert np.allclose(model.geom("red_cube").rgba[:3], looks["yellow"])
    assert np.allclose(model.geom("green_cube").rgba[:3], looks["black"])
    assert set(arm.layout()) == set(layout)
    assert act.BOWL not in arm.layout()
