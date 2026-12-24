"""Live watching: a person moves blocks with their hands and the robot copies them.

The "webcam" here is a drawn video with a moving hand. It does not show that a real
webcam works.
"""

import cv2
import numpy as np
import pytest
from test_phase4_camera import VIEW, picture

from taskmaster import act, cli, observe
from taskmaster.ask import Option, Question
from taskmaster.goals import BOWL, Goal, distance, satisfied
from taskmaster.infer import Demonstration
from taskmaster.watch import Lesson, Stillness, copy_of

START = {
    "red_cube": (0.40, -0.20),
    "green_cube": (0.58, -0.12),
    "blue_cube": (0.50, -0.02),
    BOWL: (0.40, 0.22),
}
#: Red goes to the robot's left of blue. Nobody tells the program this.
RED_LEFT = {**START, "red_cube": (0.50, 0.10)}
MIXED = {  # red is now on the robot's RIGHT of blue, so there is work to do
    "red_cube": (0.45, -0.22),
    "green_cube": (0.40, 0.05),
    "blue_cube": (0.55, -0.05),
    BOWL: START[BOWL],
}
FRAME_TIME = 0.2  # seconds between pictures, about what a slow laptop manages


class PretendWebcam:
    """Plays a list of scenes. Keys are pressed when the screen shows a question."""

    def __init__(self, scenes, keys=""):
        self.frames = [f for scene in scenes for f in scene]
        self.keys = list(keys)
        self.now = 0.0
        self.rng = np.random.default_rng(0)
        self.shown = 0

    def read(self):
        self.now += FRAME_TIME
        if not self.frames:
            raise KeyboardInterrupt  # the video is over
        frame = self.frames.pop(0)
        grain = self.rng.normal(0, 3, frame.shape)
        return np.clip(frame + grain, 0, 255).astype(np.uint8)

    def show(self, image):
        self.shown += 1

    def key(self):
        return 255  # nothing pressed

    def clock(self):
        return self.now


def still(layout, seconds=3.0):
    return [picture(layout)] * round(seconds / FRAME_TIME)


def hand_over(layout, spot, seconds=1.0, moving=True):
    """A skin-coloured arm reaching in from the side and covering ``spot``."""
    frames = []
    x, y = VIEW.camera().to_pixels([(*spot, 0.03)])[0]
    for i in range(round(seconds / FRAME_TIME)):
        frame = picture(layout)
        wobble = 25 * (i % 2) if moving else 0
        tip = (int(x) + wobble, int(y))
        cv2.line(frame, (int(x) + wobble, 719), tip, (120, 150, 205), 90)
        frames.append(frame)
    return frames


def settle(frames):
    """Every layout that Stillness accepts, and when."""
    cam, stillness, found = PretendWebcam([frames]), Stillness(), []
    while cam.frames:
        frame = cam.read()
        layout = stillness.update(frame, observe.observe(frame), cam.now, 1.0)
        if layout is not None:
            found.append((round(cam.now, 1), layout))
    return found


# --- when is the table still? ------------------------------------------------------ #


def test_a_still_table_is_accepted_after_a_moment_and_measured_well():
    found = settle(still(START, 2.0))
    assert found and found[0][0] >= 1.0
    for name, spot in START.items():
        assert distance(found[0][1][name], spot) < 0.01


def test_nothing_is_accepted_while_a_hand_is_moving():
    assert settle(hand_over(START, (0.48, -0.05), 3.0)) == []


# --- the whole thing, hands only ----------------------------------------------------- #


def lesson(cam, robot=None, answers=()):
    """A lesson with the real camera code and, if given, the real simulated arm."""
    did, said, replies = [], [], list(answers)

    def perform(layout, goal):
        did.append((layout, goal))
        if robot is None:
            return act.Outcome("done")
        act.set_layout(robot, layout)
        outcome = act.achieve(robot, act.Decision("clear", goal=goal), layout)
        did[-1] = (layout, goal, act.read_layout(robot))
        return outcome

    made = Lesson(cam.read, cam.show, cam.key, perform, say=said.append, clock=cam.clock)
    if replies:
        made.ask = lambda question: replies.pop(0)(question)
    return made, did, said


def says(goal):
    """Answer like someone who wants ``goal``."""

    def reply(question):
        for number, option in enumerate(question.options):
            if option.covers(goal):
                return number
        return "neither"

    return reply


def test_the_robot_copies_a_move_and_then_does_it_on_a_mixed_table(robot):
    wanted = Goal("left_of", "red_cube", "blue_cube")
    cam = PretendWebcam(
        [
            still(START),
            hand_over(START, START["red_cube"]),
            hand_over(RED_LEFT, RED_LEFT["red_cube"]),
            still(RED_LEFT),
            hand_over(MIXED, MIXED["blue_cube"]),
            still(MIXED, 4.0),
        ]
    )
    made, did, said = lesson(cam, robot, [says(wanted)] * 5)
    with pytest.raises(KeyboardInterrupt):
        made.run()
    assert len(did) == 2, said
    # First: exactly what the person did, from where the person started.
    before, _, result = did[0]
    assert distance(before["red_cube"], START["red_cube"]) < 0.01
    assert distance(result["red_cube"], RED_LEFT["red_cube"]) < 0.03
    # Then: what the person MEANT, on a table they had mixed up.
    before, goal, result = did[1]
    assert distance(before["red_cube"], MIXED["red_cube"]) < 0.01
    assert goal == wanted
    assert not satisfied(wanted, before)
    assert satisfied(wanted, result)


@pytest.fixture(scope="module")
def robot():
    from taskmaster import evaluate

    return evaluate.shared_robot()


def test_a_hand_resting_on_a_block_is_not_mistaken_for_a_finished_move():
    resting = hand_over(START, START["red_cube"], 4.0, moving=False)
    made, did, said = lesson(PretendWebcam([still(START), resting]))
    with pytest.raises(KeyboardInterrupt):
        made.run()
    assert did == []


def test_moving_several_blocks_is_a_new_start_and_not_a_demonstration():
    cam = PretendWebcam([still(START), hand_over(MIXED, (0.48, 0.0)), still(MIXED)])
    made, did, said = lesson(cam)
    with pytest.raises(KeyboardInterrupt):
        made.run()
    assert did == []
    assert any("one thing" in line for line in said)


def test_questions_are_answered_with_one_key_in_the_window():
    made, _, _ = lesson(PretendWebcam([still(START)]))
    options = (Option("a"), Option("b"))
    question = Question("a or b?", options)
    for pressed, expected in [("1", 0), ("2", 1), ("n", "neither"), ("d", "unsure")]:
        presses = [255, ord("x"), ord(pressed)]
        made.key = lambda presses=presses: presses.pop(0)
        made.read = lambda: picture(START)
        assert made.ask(question) == expected


def test_q_quits():
    cam = PretendWebcam([still(START)])
    made, _, _ = lesson(cam)
    made.key = lambda: ord("q")
    with pytest.raises(KeyboardInterrupt):
        made.run()


def test_copying_means_the_same_spot_or_the_bowl():
    assert copy_of(Demonstration(START, RED_LEFT)) == Goal(
        "at_position", "red_cube", spot=RED_LEFT["red_cube"]
    )
    dropped = {**START, "red_cube": (0.41, 0.21)}
    assert copy_of(Demonstration(START, dropped)) == Goal("in_bowl", "red_cube")


# --- the webcam itself --------------------------------------------------------------- #


def test_no_webcam_is_explained(capsys):
    assert cli.main(["watch", "--camera", "99"]) == 1
    assert "No webcam at number 99" in capsys.readouterr().out


def test_the_webcam_is_asked_for_a_picture_big_enough_to_read_markers(monkeypatch):
    asked = {}

    class Fake:
        def __init__(self, index):
            pass

        def isOpened(self):  # noqa: N802 (OpenCV's name)
            return True

        def set(self, what, value):
            asked[what] = value

    monkeypatch.setattr(cv2, "VideoCapture", Fake)
    observe.open_webcam(0)
    assert asked[cv2.CAP_PROP_FRAME_WIDTH] == 1280
    assert asked[cv2.CAP_PROP_FRAME_HEIGHT] == 720
