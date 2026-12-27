"""Live watching: a person moves blocks with their hands and the robot copies them.

The "webcam" here is a drawn video with a moving hand. It does not show that a real
webcam works.
"""

import re

import cv2
import numpy as np
import pytest
from test_phase4_camera import VIEW, picture

from taskmaster import cli, observe
from taskmaster.act import Outcome
from taskmaster.arm_window import ArmWindow
from taskmaster.goals import BOWL, Goal, distance, satisfied
from taskmaster.infer import Demonstration
from taskmaster.watch import InMind, Lesson, Move, Stillness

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


class PretendArm:
    """Notes what it is asked to do. ``fails`` maps "copy" or "goal" to a status."""

    def __init__(self, **fails):
        self.laid, self.matched, self.done, self.fails = [], [], [], fails

    def lay(self, table):
        self.laid.append(dict(table))

    def match(self, table, moved):
        self.matched.append((dict(table), list(moved)))
        return {name: Outcome(self.fails.get("copy", "done")) for name in moved}

    def do(self, goal):
        self.done.append(goal)
        return Outcome(self.fails.get("goal", "done"))

    def layout(self):
        return dict((self.matched or [(self.laid[-1], [])])[-1][0])


class RealArm(PretendArm):
    """The real simulated arm without its window. Also notes its table after every job."""

    def __init__(self, things=None, learned=None):
        super().__init__()
        colours = things.colours if things else dict
        self.arm = ArmWindow(None, None, None, colours, window=False, learned=learned)
        self.tables = []

    def _note(self, result):
        self.tables.append(self.arm.layout())
        return result

    def lay(self, table):
        super().lay(table)
        self._note(self.arm.lay(table))

    def match(self, table, moved):
        super().match(table, moved)
        return self._note(self.arm.match(table, moved))

    def do(self, goal):
        super().do(goal)
        return self._note(self.arm.do(goal))

    def layout(self):
        return self.arm.layout()


def play(
    cam, arm, reply=None, press_g=lambda: False, picks=(), save=None, things=None, learned=None
):
    """Play a video to a lesson until it is over. Returns everything the program said.

    ``reply`` answers the questions; None means that the person ignores them. ``picks``
    are chosen with the number keys as soon as they are offered.
    """
    said, picks, on_screen = [], list(picks), {}
    made = Lesson(cam.read, cam.show, None, arm, said.append, cam.clock, things, save, learned)
    real_wait = made.wait_until_still

    def wait(*args, keys=None, **rest):
        on_screen["talk"] = keys
        return real_wait(*args, keys=keys, **rest)

    def key():
        talk = on_screen.get("talk")
        if talk is None:
            return cam.key()
        question = talk.last.decision.question if talk.last else None
        answer = reply(question) if question is not None and reply else None
        if answer is not None:
            words = {"neither": ord("n"), "unsure": ord("d")}
            return words[answer] if answer in words else ord("1") + answer
        if picks and not talk.in_mind.given:
            offered = dict(re.findall(r"(\d) = (.+?)(?=   |$)", talk.in_mind.lines()[-1]))
            for number, option in offered.items():
                if option == picks[0]:
                    picks.pop(0)
                    return ord(number)
        return ord("g") if press_g() else 255

    made.wait_until_still, made.key = wait, key
    with pytest.raises(KeyboardInterrupt):
        made.run()
    return said


def once(condition):
    """True the first time that ``condition`` holds, and never again."""
    left = [True]
    return lambda: bool(left and condition() and left.pop())


def says(goal):
    """Answer like someone who wants ``goal``."""

    def reply(question):
        for number, option in enumerate(question.options):
            if option.covers(goal):
                return number
        return "neither"

    return reply


def moved(layout, name, spot):
    return {**layout, name: spot}


def scene(before, after, name):
    """A hand takes ``name`` from one place to the other."""
    return [hand_over(before, before[name]), hand_over(after, after[name]), still(after)]


GREEN_TOO = moved(RED_LEFT, "green_cube", (0.38, -0.20))
BLUE_TOO = moved(GREEN_TOO, "blue_cube", (0.58, -0.10))


def test_the_robot_follows_move_after_move_and_never_starts_over():
    """No key is pressed at all. It moves the block you moved, and nothing else."""
    cam = PretendWebcam(
        [
            still(START),
            *scene(START, RED_LEFT, "red_cube"),
            *scene(RED_LEFT, GREEN_TOO, "green_cube"),
            *scene(GREEN_TOO, BLUE_TOO, "blue_cube"),
        ]
    )
    arm = RealArm()
    said = play(cam, arm)
    assert len(arm.laid) == 1, "its blocks were laid out again"
    assert [names for _, names in arm.matched] == [["red_cube"], ["green_cube"], ["blue_cube"]]
    cubes = ("red_cube", "green_cube", "blue_cube")
    for before, after, name in zip(arm.tables, arm.tables[1:], cubes, strict=False):
        for other in set(cubes) - {name}:
            assert distance(before[other], after[other]) < 0.002, f"{other} moved with {name}"
    assert all(distance(arm.tables[-1][name], BLUE_TOO[name]) < 0.015 for name in cubes), said
    assert said.count("The robot copied you.") == 3


def test_several_things_moved_at_once_are_all_copied():
    cam = PretendWebcam([still(START), hand_over(MIXED, (0.48, 0.0)), still(MIXED)])
    arm = PretendArm()
    play(cam, arm)
    ((_, names),) = arm.matched
    assert set(names) == {"red_cube", "green_cube", "blue_cube"}


LEFT = Goal("left_of", "red_cube", "blue_cube")


def test_g_does_what_was_meant_even_after_the_things_were_mixed():
    """The goal that was confirmed is kept while moves for mixing raise new questions."""
    away = moved(RED_LEFT, "red_cube", (0.42, -0.22))
    aside = moved(away, "green_cube", (0.38, 0.10))
    cam = PretendWebcam(
        [
            still(START),
            *scene(START, RED_LEFT, "red_cube"),
            *scene(RED_LEFT, away, "red_cube"),
            *scene(away, aside, "green_cube"),
        ]
    )
    arm = RealArm()

    def only_the_first(question):
        return says(LEFT)(question) if len(arm.matched) == 1 else None

    mixed = once(lambda: len(arm.matched) == 3)
    play(cam, arm, reply=only_the_first, press_g=mixed)
    assert arm.done == [LEFT]
    assert not satisfied(LEFT, arm.tables[-2]) and satisfied(LEFT, arm.tables[-1])


def test_after_g_the_robot_goes_back_to_your_table():
    away = moved(RED_LEFT, "red_cube", (0.42, -0.22))
    cam = PretendWebcam(
        [
            still(START),
            *scene(START, RED_LEFT, "red_cube"),
            *scene(RED_LEFT, away, "red_cube"),
            *scene(away, moved(away, "green_cube", (0.38, 0.10)), "green_cube"),
        ]
    )
    arm = RealArm()
    second = once(lambda: len(arm.matched) == 2)
    play(cam, arm, reply=says(LEFT), press_g=second)
    assert len(arm.laid) == 1 and len(arm.done) == 1 and len(arm.matched) == 3
    assert distance(arm.tables[-1]["red_cube"], away["red_cube"]) < 0.015


def test_g_without_a_goal_does_nothing():
    arm = PretendArm()
    play(PretendWebcam([still(START)]), arm, press_g=lambda: True)
    assert arm.done == []


def test_t_lays_the_blocks_out_again():
    cam, arm = PretendWebcam([still(START, 6.0)]), PretendArm()
    pressed = once(lambda: len(arm.laid) == 1)
    made = Lesson(cam.read, cam.show, None, arm, lambda _: None, cam.clock)
    made.key = lambda: ord("t") if pressed() else 255
    with pytest.raises(KeyboardInterrupt):
        made.run()
    assert len(arm.laid) == 2


def test_a_hand_resting_on_a_block_is_not_mistaken_for_a_finished_move():
    resting = hand_over(START, START["red_cube"], 4.0, moving=False)
    arm = PretendArm()
    play(PretendWebcam([still(START), resting]), arm)
    assert arm.matched == []


def test_a_failed_copy_is_said_and_does_not_stop_the_loop():
    cam = PretendWebcam(
        [
            still(START),
            *scene(START, RED_LEFT, "red_cube"),
            *scene(RED_LEFT, GREEN_TOO, "green_cube"),
        ]
    )
    arm = PretendArm(copy="blocked")
    said = play(cam, arm)
    assert len(arm.matched) == 2
    assert any("blocked" in line for line in said)


def test_questions_are_answered_with_one_key_in_the_window():
    for key, expected in [("1", 0), ("2", 1), ("n", "neither"), ("d", "unsure")]:
        move = Move(Demonstration(START, RED_LEFT), InMind(list(START)), lambda _: None)
        heard = []
        move.dialogue.answer = heard.append
        for ignored in (255, ord("x"), ord("0"), ord("3")):
            move.answer(ignored)
        assert heard == []
        move.answer(ord(key))
        assert heard == [expected]


def test_q_quits():
    cam = PretendWebcam([still(START)])
    made = Lesson(cam.read, cam.show, lambda: ord("q"), PretendArm(), print, cam.clock)
    with pytest.raises(KeyboardInterrupt):
        made.run()
    assert cam.frames  # it did not wait for the end of the video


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
