"""One blank A4 sheet instead of printed markers, on a desk like the owner's.

The desk is a drawing, but its colours, shadow and camera noise were measured in a photo
of the real one: an orange table, three bottle caps, a laptop camera close by, and the
person's own shadow over half of the paper.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np
import pytest
import test_things
from test_things import OBJECTS, photo
from test_watch import FRAME_TIME, PretendWebcam, says

from taskmaster.arm_window import ArmWindow
from taskmaster.goals import Goal, distance, satisfied
from taskmaster.observe import Camera
from taskmaster.paper import SHEET_CORNERS, crossing, find_paper
from taskmaster.synthetic import HEIGHT, WIDTH, View
from taskmaster.things import Things
from taskmaster.watch import Lesson

# The robot stands on the camera's side: that is 180 degrees for ``View``.
LAPTOP = View(tilt=33, side=178, distance=0.62, zoom=0.9)
FRONT = View(tilt=50, side=180, distance=0.65, zoom=0.9)
ABOVE = View(tilt=80, side=190, distance=0.70, zoom=0.9)
VIEWS = {"laptop": LAPTOP, "front": FRONT, "above": ABOVE}


@dataclass(frozen=True)
class CloseView(View):
    """The laptop looks over the near edge of the paper, which is below the picture."""

    ahead: float = 0.06  # how far behind the middle of the paper it aims

    def camera(self):
        straight = super().camera()
        shift = straight.rotation @ np.array([self.ahead, 0.0, 0.0])
        return Camera(straight.matrix, straight.rotation, straight.translation - shift)


#: Fitted to the corners in the owner's second photo. The table ends behind the paper.
CLOSE = CloseView(tilt=34, side=183, distance=0.483, zoom=0.81)
TABLES = {"orange": (96, 145, 215), "dark": (45, 50, 60), "wood": (100, 130, 150)}
CAPS = ("red", "green", "blue")
OBJECTS.update(
    {  # radius and height at the 4/3 scale of the paper
        "red": (0.020, 0.018, (65, 69, 228), None),
        "green": (0.020, 0.022, (115, 185, 112), None),
        "blue": (0.020, 0.018, (178, 139, 66), None),
    }
)


@lru_cache
def desk(view, table="orange"):
    """The empty sheet on the table, with a dark jumper behind it."""
    image = np.full((HEIGHT, WIDTH, 3), TABLES[table], np.uint8)
    camera = view.camera()
    table_ends = 0.635 if isinstance(view, CloseView) else 0.72
    behind = camera.to_pixels([(table_ends, 0.0, 0.0)])[0][1]
    cv2.rectangle(image, (0, 0), (WIDTH, max(int(behind), 0)), (14, 18, 14), -1)
    sheet = camera.to_pixels([(x, y, 0) for x, y in SHEET_CORNERS.values()])
    cv2.fillConvexPoly(image, sheet.round().astype(np.int32), (239, 243, 240))
    return cv2.GaussianBlur(image, (0, 0), 0.8)


@lru_cache
def grain():
    return np.random.default_rng(0).standard_normal((HEIGHT, WIDTH, 3), np.float32)


def with_shadow(image, where, noise=3.0, seed=0):
    """A person's soft shadow. ``where`` is its middle as a share of the width, or None."""
    out = image.astype(np.float32)
    if where is not None:
        dark = np.zeros(image.shape[:2], np.float32)
        middle = (int(where * WIDTH), int(0.45 * HEIGHT))
        cv2.ellipse(dark, middle, (330, 330), 0, 0, 360, 1, -1)
        dark = cv2.GaussianBlur(dark, (0, 0), 25)[..., None]
        out *= 1 - dark * (1 - np.array([0.50, 0.57, 0.56], np.float32))
    out += noise * np.roll(grain(), 7919 * seed)  # a different picture for every seed
    return np.clip(out, 0, 255).astype(np.uint8)


def snap(layout, view=LAPTOP, shadow=0.35, light=1.0, seed=0):
    return with_shadow(photo(layout, view, light, seed), shadow, seed=seed)


@pytest.fixture(autouse=True)
def on_the_desk(monkeypatch):
    """Let ``photo`` put its things on the paper."""
    monkeypatch.setattr(test_things, "picture", lambda layout, view: desk(view))


# --- finding the paper ------------------------------------------------------------------ #


@pytest.mark.parametrize("view", VIEWS.values(), ids=VIEWS)
@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("shadow", [None, 0.1, 0.35, 0.8])
def test_positions_measured_from_the_paper_are_right(view, table, shadow):
    found = find_paper(with_shadow(desk(view, table), shadow))
    assert found is not None
    for spot in [(0.38, 0.15), (0.38, -0.15), (0.58, 0.15), (0.58, -0.15), (0.48, 0.0)]:
        pixel = view.camera().to_pixels([(*spot, 0.0)])[0]
        assert distance(found.camera.to_table(pixel), spot) < 0.01


def test_a_bottle_cap_becomes_the_size_of_the_arms_cubes():
    near_left, near_right = SHEET_CORNERS[0], SHEET_CORNERS[1]
    metres_per_real_metre = distance(near_left, near_right) / 0.297
    assert 0.03 * metres_per_real_metre == pytest.approx(0.04)


def test_no_paper_no_answer():
    assert find_paper(np.full((720, 1280, 3), TABLES["orange"], np.uint8)) is None


@pytest.mark.parametrize("zoom", [0.75, 0.8, 0.85])
@pytest.mark.parametrize("shadow", [None, 0.35, 0.6])
def test_three_sides_are_enough_when_the_near_edge_is_out_of_view(zoom, shadow):
    view = replace(CLOSE, distance=0.43, zoom=zoom)
    near = view.camera().to_pixels([(*SHEET_CORNERS[i], 0) for i in (0, 1)])
    assert (near[:, 1] > HEIGHT).all()  # both near corners really are out of view
    found = find_paper(with_shadow(desk(view), shadow))
    assert found is not None
    for spot in [(0.43, 0.1), (0.43, -0.1), (0.58, 0.15), (0.58, -0.15), (0.50, 0.0)]:
        pixel = view.camera().to_pixels([(*spot, 0.0)])[0]
        # The zoom is a guess here, so this is less exact than with four corners.
        assert distance(found.camera.to_table(pixel), spot) < 0.02


def test_a_sheet_with_a_hidden_side_is_refused_and_the_person_is_told():
    for shift in (-420, 420):  # the left or the right side is out of view
        image = np.roll(desk(CLOSE), shift, axis=1)
        if shift < 0:
            image[:, shift:] = image[:, shift - 1 : shift]
        else:
            image[:, :shift] = image[:, shift : shift + 1]
        seen = Things(paper=True).find_table(image)
        assert seen.camera is None
        assert "cannot find the paper" in seen.problems[0]
        assert "left and right side in view" in seen.problems[1]


# --- things on the paper ------------------------------------------------------------------- #


def taught(view, names=CAPS, shadow=0.35):
    things, table = Things(paper=True), {}
    for number, name in enumerate(names):  # from left to right in the picture
        table[name] = (0.44 + 0.03 * number, 0.12 - 0.11 * number)
    assert things.meet(snap(table, view, shadow), len(names)), things.trouble
    return things


def test_all_three_are_met_at_once_and_a_wrong_number_is_explained():
    things = Things(paper=True)
    assert not things.meet(snap({"red": (0.45, 0.1), "blue": (0.5, -0.1)}), 3)
    assert "I see 2 things" in things.trouble
    alike = {"red": (0.45, 0.12), "blue": (0.5, 0.0)}
    twice = snap(alike)
    other = snap({"red": (0.45, -0.12)})
    twice[:, 760:] = other[:, 760:]  # a second red cap
    assert not things.meet(twice, 3)
    assert "too much like" in things.trouble and things.known == []


def test_things_side_by_side_do_not_seem_to_swap_places():
    """Two caps equally far away, as in the owner's photo, were numbered at random."""
    things = Things(paper=True)
    table = {"blue": (0.50, 0.11), "red": (0.46, 0.0), "green": (0.50, -0.11)}
    first = things.see_anything(snap(table, CLOSE)).layout
    assert len(first) == 3
    for seed in range(1, 6):
        for name, spot in things.see_anything(snap(table, CLOSE, seed=seed)).layout.items():
            assert distance(spot, first[name]) < 0.01


def test_bottle_caps_are_called_by_their_own_colour_even_in_the_shade():
    for view in (LAPTOP, CLOSE):
        for shadow in (None, 0.35, 0.7):
            assert tuple(taught(view, shadow=shadow).names) == CAPS


@pytest.mark.parametrize("view", VIEWS.values(), ids=VIEWS)
@pytest.mark.parametrize("names", [CAPS, ("lemon", "cap", "matchbox")])
def test_things_are_told_apart_while_the_shadow_wanders(view, names):
    things = taught(view, names)
    spots = [(0.40, -0.13), (0.57, 0.02), (0.42, 0.12)]
    shadows = (None, 0.15, 0.5, 0.65, 0.9)
    for number, shadow in enumerate(shadows):
        turn = number % 3
        table = dict(zip(names, spots[turn:] + spots[:turn], strict=True))
        light = (0.75, 1.0, 1.1)[turn]
        seen = things.see(snap(table, view, shadow, light, seed=number))
        assert set(seen.layout) == set(things.names), (shadow, seen.problems)
        for name, real in zip(things.names, names, strict=True):
            assert distance(seen.layout[name], table[real]) < 0.015


def test_a_shadow_alone_is_never_a_thing():
    things = taught(LAPTOP, shadow=None)
    for shadow in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        assert things.see(snap({}, shadow=shadow)).layout == {}
    things = taught(LAPTOP, shadow=0.35)  # and neither is a shadow that has gone
    assert things.see(snap({}, shadow=None)).layout == {}


@pytest.mark.parametrize("view", [LAPTOP, CLOSE], ids=["laptop", "close"])
def test_a_hand_on_the_edge_does_not_lose_the_table_but_a_moved_camera_is_noticed(view):
    things = taught(view)
    table = {"red": (0.40, -0.10), "green": (0.55, 0.0), "blue": (0.44, 0.12)}
    image = snap(table, view)
    corner = view.camera().to_pixels([(*SHEET_CORNERS[2], 0)])[0]
    x, y = (int(v) for v in corner)
    cv2.circle(image, (x - 10, y + 20), 70, (68, 95, 110), -1)  # a hand on one corner
    assert things.see(image).camera is not None

    for turn, closer in [(2, 0), (0, 0.03), (20, 0)]:
        bumped = replace(view, side=view.side + turn, distance=view.distance - closer)
        seen = things.see(snap(table, bumped))
        if seen.camera is None:
            assert "moved" in seen.problems[0], (turn, closer)
        else:  # it found the paper again, so it must be right about the new place
            for name, spot in table.items():
                assert distance(seen.layout[name], spot) < 0.02, (turn, closer)


# --- the whole thing, on a desk like the owner's ----------------------------------------------- #


@pytest.mark.parametrize("view", [LAPTOP, CLOSE], ids=["laptop", "close"])
def test_the_robot_copies_a_person_with_one_sheet_and_three_bottle_caps(view):
    first = {"red": (0.40, -0.13), "green": (0.57, -0.08), "blue": (0.46, 0.0)}
    after = {**first, "red": (0.46, 0.13)}  # left of blue, also in the picture
    mixed = {"red": (0.44, -0.12), "green": (0.40, 0.09), "blue": (0.56, 0.0)}

    def still(layout, seconds=2.4, shadow=0.35):
        return [snap(layout, view, shadow)] * round(seconds / FRAME_TIME)

    cam = PretendWebcam(
        [
            still({"red": first["red"]}, shadow=0.5),
            still({"red": first["red"], "green": first["green"]}),
            still(first, 5.0, shadow=0.6),
            still(after, shadow=0.2),
            still(mixed, 4.0),
        ]
    )
    things, did, said = Things(paper=True), [], []
    arm = ArmWindow(cam.read, cam.show, cam.key, colours=things.colours, window=False)

    def perform(layout, goal):
        outcome = arm.perform(layout, goal)
        did.append((goal, layout, arm.layout()))
        return outcome

    lesson = Lesson(cam.read, cam.show, cam.key, perform, said.append, cam.clock, things=things)
    wanted = Goal("left_of", "red", "blue")
    lesson.ask = says(wanted)
    with pytest.raises(KeyboardInterrupt):
        lesson.run()
    assert len(did) == 2, said
    assert distance(did[0][2]["red"], after["red"]) < 0.03
    goal, before, result = did[1]
    assert goal == wanted
    assert not satisfied(goal, before) and satisfied(goal, result)


# --- real rooms are messy --------------------------------------------------------------- #


def messy_room(rng):
    """Bright shapes of every kind: windows, lamps, sleeves, thin slivers, glare."""
    image = np.full((720, 1280, 3), rng.integers(20, 200), np.uint8)
    for _ in range(rng.integers(1, 12)):
        points = rng.integers([-200, -200], [1480, 920], (rng.integers(3, 7), 2))
        if rng.random() < 0.4:  # squeeze it into a sliver
            points[:, 1] = points[0, 1] + (points[:, 1] - points[0, 1]) * rng.uniform(0, 0.3)
        colour = [int(rng.integers(60, 256))] * 3
        cv2.fillPoly(image, [points.astype(np.int32)], colour)
    if rng.random() < 0.5:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(1, 25))
    return image


def test_a_messy_room_never_crashes_the_search():
    for seed in range(150):
        find_paper(messy_room(np.random.default_rng(seed)))


def test_edges_that_never_meet_are_not_a_sheet_of_paper():
    """The crash of the first try with a real webcam: two neighbouring edges in line."""
    edge = _line((100, 300), (1180, 300))
    assert crossing(edge, edge) is None
    assert crossing(edge, _line((100, 300), (1180, 310))) is None
    assert np.allclose(crossing(_line((0, 0), (10, 0)), _line((5, -5), (5, 5))), (5, 0))


def _line(a, b):
    """a*x + b*y = c through two points."""
    (x, y), (dx, dy) = a, np.subtract(b, a) / np.hypot(*np.subtract(b, a))
    return np.array([dy, -dx, dy * x - dx * y])
