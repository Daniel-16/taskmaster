"""Recording an arrangement. The webcam is drawn, so nothing is written to results/."""

import json

import pytest
from test_watch import FRAME_TIME, MIXED, RED_LEFT, START, PretendWebcam, hand_over, still

from taskmaster import cli
from taskmaster.goals import distance
from taskmaster.show import DemoFile, Showing, check_name, demonstrations, read_demos

LINED_UP = {**MIXED, "green_cube": (0.50, -0.135)}
MOVE_1 = [
    still(START),
    hand_over(START, START["red_cube"]),
    hand_over(RED_LEFT, RED_LEFT["red_cube"]),
    still(RED_LEFT),
]
MIX = [hand_over(MIXED, MIXED["blue_cube"]), still(MIXED, 4.0)]
MOVE_2 = [hand_over(LINED_UP, LINED_UP["green_cube"]), still(LINED_UP)]


def record(scenes, path, use="train", undo_at=None):
    """Play the scenes to a recording session. No key is pressed, except u if asked."""
    cam, said = PretendWebcam(scenes), []
    file = DemoFile(path)

    def key():
        return ord("u") if undo_at and abs(cam.now - undo_at) < FRAME_TIME / 2 else 255

    showing = Showing(cam.read, cam.show, key, "line", use, file, say=said.append, clock=cam.clock)
    with pytest.raises(KeyboardInterrupt):
        showing.run()
    return file, said


@pytest.fixture
def path(tmp_path):
    return tmp_path / "arrangements" / "demos.jsonl"


def test_moves_are_saved_one_after_another_without_any_key(path):
    record([*MOVE_1, *MIX, *MOVE_2], path)
    first, second = read_demos(path)
    assert (first["moved"], second["moved"]) == ("red_cube", "green_cube")
    assert first["arrangement"] == "line" and first["use"] == "train" and first["session"] == 1
    for saved, before, after in ((first, START, RED_LEFT), (second, MIXED, LINED_UP)):
        for name in ("red_cube", "green_cube", "blue_cube"):
            assert distance(saved["before"][name], before[name]) < 0.01
            assert distance(saved["after"][name], after[name]) < 0.01


def test_moving_only_one_thing_is_not_a_mix_and_is_not_saved(path):
    """Otherwise a slow mix would be recorded as a move, with the wrong meaning."""
    pushed = {**RED_LEFT, "green_cube": (0.40, -0.05)}
    aside = [hand_over(pushed, pushed["green_cube"]), still(pushed, 4.0)]
    file, said = record([*MOVE_1, *aside, *MIX, *MOVE_2], path)
    assert [r["moved"] for r in file.mine] == ["red_cube", "green_cube"]


def test_u_removes_the_last_move(path):
    seconds = sum(len(scene) for scene in MOVE_1) * FRAME_TIME
    file, said = record([*MOVE_1, *MIX], path, undo_at=seconds + 1.0)
    assert "Removed the last move." in said
    assert file.mine == [] and read_demos(path) == []


def test_undo_never_touches_an_earlier_session(path):
    record(MOVE_1, path)
    earlier = path.read_text()
    later = DemoFile(path)
    assert later.session == 2
    assert later.undo() is False
    assert path.read_text() == earlier


def test_test_moves_are_never_given_out_for_training(path):
    record(MOVE_1, path, use="test")
    records = read_demos(path)
    assert demonstrations(records, "line", "train") == []
    (demo,) = demonstrations(records, "line", "test")
    assert demo.moved() == ["red_cube"]
    assert demonstrations(records, "corner", "test") == []


def test_no_picture_and_no_name_is_saved(path):
    record(MOVE_1, path)
    (saved,) = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {"arrangement", "use", "session", "day", "moved", "before", "after"}
    assert set(saved) == expected


@pytest.mark.parametrize("name", ["", "In A Line", "../line", "line1", "_x"])
def test_odd_names_are_refused(name, capsys):
    with pytest.raises(ValueError):
        check_name(name)
    with pytest.raises(SystemExit):
        cli.main(["show", name])


def test_no_webcam_is_explained_and_saves_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["show", "line", "--camera", "99"]) == 1
    assert "No webcam at number 99" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
