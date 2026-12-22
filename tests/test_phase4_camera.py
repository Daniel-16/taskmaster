"""Phase 4 gate: pictures -> positions, on drawings whose true layout we know.

None of this shows that a REAL webcam works. See the checklist in README.md.
"""

from functools import lru_cache

import cv2
import numpy as np
import pytest

from taskmaster import cli, evaluate, observe, synthetic
from taskmaster.goals import BOWL, KINDS, distance
from taskmaster.observe import CameraError, capture
from taskmaster.synthetic import LIGHTS, View, random_view, render

LAYOUT = {
    "red_cube": (0.40, -0.20),
    "green_cube": (0.55, -0.10),
    "blue_cube": (0.45, 0.05),
    BOWL: (0.48, 0.23),
}
VIEW = View(tilt=55, side=0, distance=1.2, zoom=0.9)


def picture(layout=LAYOUT, view=VIEW, seed=0, hide_markers=()) -> np.ndarray:
    """A pretend photograph. Drawn once per different table, then copied."""
    taped = tuple(synthetic.MARKERS.items())
    return _draw(tuple(layout.items()), view, seed, hide_markers, taped).copy()


@lru_cache(maxsize=32)
def _draw(layout, view, seed, hide_markers, taped) -> np.ndarray:
    return render(dict(layout), view, "normal", np.random.default_rng(seed), hide_markers)


# --- gate: accuracy over angles and lighting ------------------------------------ #


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    return evaluate.run_camera(seeds=3, out=tmp_path_factory.mktemp("results"))


def test_gate_positions_are_accurate_from_every_angle_and_light(records):
    pictures = [r for r in records if r["test"] == "position"]
    assert {(r["tilt"], r["light"]) for r in pictures} == {
        (t, li) for t in evaluate.TILTS for li in LIGHTS
    }
    errors = [e for r in pictures for e in r["error_mm"].values()]
    found = [e for e in errors if e is not None]
    assert len(found) >= 0.95 * len(errors)
    assert np.median(found) < 5
    # The gripper misses a block if it is about 20 mm off, so stay well under that.
    assert np.percentile(found, 95) < 10


def test_gate_pictures_drive_the_full_pipeline(records):
    runs = [r for r in records if r["test"] == "picture_to_arm"]
    assert {r["kind"] for r in runs} == set(KINDS)
    assert sum(r["success"] for r in runs) >= 0.8 * len(runs)


# --- gate: missing markers, missing blocks, no webcam ----------------------------- #


@pytest.mark.parametrize("hidden", [(0,), (3,), (1, 2), (0, 1, 2, 3)])
def test_gate_missing_markers_are_named(hidden):
    seen = observe.observe(picture(hide_markers=hidden))
    assert seen.layout == {} and seen.camera is None
    assert all(str(number) in seen.problems[0] for number in hidden)


def test_gate_missing_block_is_named_and_the_rest_still_found():
    layout = {k: v for k, v in LAYOUT.items() if k != "green_cube"}
    seen = observe.observe(picture(layout))
    assert set(seen.layout) == set(layout)
    assert seen.problems == ["I cannot see the green block."]


def test_gate_empty_table():
    seen = observe.observe(picture({}))
    assert seen.layout == {} and len(seen.problems) == 4


def test_gate_no_webcam(capsys):
    with pytest.raises(CameraError, match="No webcam at number 99"):
        observe.open_webcam(99)
    assert cli.main(["teach", "--camera", "99"]) == 1
    assert "No webcam at number 99" in capsys.readouterr().out


def test_a_picture_of_nothing_is_not_a_crash():
    for image in (np.zeros((480, 640, 3), np.uint8), np.full((480, 640, 3), 255, np.uint8)):
        assert "cannot see marker" in observe.observe(image).problems[0]


# --- things that go wrong on real tables ------------------------------------------- #


def test_mirrored_pictures_are_refused():
    seen = observe.observe(cv2.flip(picture(), 1))
    assert seen.layout == {}
    assert any("mirror" in p for p in seen.problems)


@pytest.mark.parametrize("order", [(1, 0, 2, 3), (0, 1, 3, 2), (1, 2, 3, 0), (3, 0, 1, 2)])
def test_misplaced_markers_are_refused(order, monkeypatch):
    """Two markers swapped, or the right order started from the wrong corner."""
    taped = {number: observe.MARKERS[corner] for number, corner in enumerate(order)}
    monkeypatch.setattr(synthetic, "MARKERS", taped)
    seen = observe.observe(picture())
    assert seen.layout == {} and "wrong places" in seen.problems[0]


def test_red_things_off_the_table_are_ignored():
    image = picture()
    cv2.circle(image, (60, 60), 40, (40, 35, 200), -1)
    seen = observe.observe(image)
    assert distance(seen.layout["red_cube"], LAYOUT["red_cube"]) < 0.01


def test_a_second_red_thing_on_the_table_is_mentioned():
    image = picture()
    x, y = VIEW.camera().to_pixels([(0.50, -0.30, 0.02)])[0].astype(int).tolist()
    cv2.circle(image, (x, y), 24, (40, 35, 200), -1)
    assert any("red things" in p for p in observe.observe(image).problems)


def test_a_block_standing_on_the_disc_is_found():
    seen = observe.observe(picture({**LAYOUT, "red_cube": (0.50, 0.25)}))
    assert distance(seen.layout["red_cube"], seen.layout[BOWL]) < 0.05
    assert distance(seen.layout[BOWL], LAYOUT[BOWL]) < 0.01


# --- whose left -------------------------------------------------------------------- #


@pytest.mark.parametrize("side, where", [(0, "RIGHT"), (180, "LEFT"), (90, "BOTTOM"), (270, "TOP")])
def test_left_is_the_robots_left_from_every_seat(side, where):
    """side=0 sits opposite the robot, so the robot's left is on the picture's right."""
    seen = observe.observe(picture(view=View(60, side, 1.8, 0.9)))
    assert seen.layout["blue_cube"][1] > seen.layout["red_cube"][1]  # never flips
    assert f"which is the {where} of" in observe.side_note(seen.camera)


# --- the key-press loop --------------------------------------------------------------- #


def press(*keys):
    replies = iter(keys)
    return lambda: next(replies)


def test_capture_waits_for_space_and_shows_the_overlay():
    shown = []
    seen = capture("Demo 1 BEFORE", picture, shown.append, press(-1, -1, ord(" ")))
    assert set(seen.layout) == set(LAYOUT)
    assert len(shown) == 3
    assert not np.array_equal(shown[0], picture())  # something was drawn on it


def test_capture_refuses_a_picture_without_all_markers():
    pictures = iter([picture(hide_markers=(2,)), picture()])
    shown = []
    seen = capture("t", lambda: next(pictures), shown.append, press(ord(" "), ord(" ")))
    assert len(shown) == 2 and seen.camera is not None


def test_capture_can_be_quit():
    assert capture("t", picture, lambda image: None, press(ord("q"))) is None


# --- the commands ----------------------------------------------------------------------- #


def test_teach_and_run_from_picture_files(tmp_path, monkeypatch, capsys):
    other = {"green_cube": (0.40, 0.0), "blue_cube": (0.5, -0.2), BOWL: (0.53, 0.19)}
    tables = [
        LAYOUT,
        {**LAYOUT, "red_cube": (0.46, 0.25)},
        {**other, "red_cube": (0.58, 0.05)},
        {**other, "red_cube": (0.54, 0.17)},
    ]
    files = []
    for number, table in enumerate(tables):
        files.append(str(tmp_path / f"{number}.png"))
        cv2.imwrite(files[-1], picture(table, seed=number))
    goal = str(tmp_path / "goal.json")
    assert cli.main(["teach", "--images", *files, "--goal", goal]) == 0
    assert "red in the bowl" in capsys.readouterr().out
    assert cli.main(["run", "--images", files[0], "--goal", goal]) == 0
    assert "Result: done" in capsys.readouterr().out


def test_unreadable_or_unpaired_pictures_are_explained(tmp_path, capsys):
    assert cli.main(["teach", "--images", "nope.png", "nope2.png"]) == 1
    assert cli.main(["teach", "--images", "one.png"]) == 1
    out = capsys.readouterr().out
    assert "cannot read" in out and "pairs" in out


def test_the_printed_sheet_has_four_readable_markers_at_true_size(tmp_path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    page = observe.marker_pages()[0]
    page.set_dpi(254)  # 100 pixels per centimetre
    canvas = FigureCanvasAgg(page)
    canvas.draw()
    image = cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    markers = observe.find_markers(image)
    assert set(markers) == {0, 1, 2, 3}
    for corners in markers.values():
        side = np.linalg.norm(corners[1] - corners[0]) / 100  # centimetres
        assert side == pytest.approx(observe.MARKER_SIZE * 100, abs=0.05)

    out = tmp_path / "sheet.pdf"
    assert cli.main(["markers", "--out", str(out)]) == 0
    assert out.read_bytes().startswith(b"%PDF")


def test_random_views_always_contain_the_markers():
    rng = np.random.default_rng(0)
    for tilt in (35, 60, 88):
        view = random_view(rng, tilt)
        assert set(observe.find_markers(picture(view=view))) == {0, 1, 2, 3}
