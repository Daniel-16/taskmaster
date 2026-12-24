"""Lessons with real people: what is saved, and what the README may say about it.

The people in these tests are drawn or made up, so nothing here is written to results/.
"""

import json
import re
from pathlib import Path

import pytest
from test_watch import MIXED, RED_LEFT, START, PretendWebcam, hand_over, says, still

from taskmaster import cli, evaluate
from taskmaster.act import Outcome
from taskmaster.goals import Goal, distance
from taskmaster.watch import InMind, Lesson

ROOT = Path(__file__).parent.parent
LEFT = Goal("left_of", "red_cube", "blue_cube")
NEAR = Goal("near", "red_cube", "blue_cube")
SPOT = Goal("at_position", "red_cube", spot=(0.5, 0.1))


def one_move(*after):
    """Red is moved to the left of blue, then whatever ``after`` shows."""
    return PretendWebcam(
        [
            still(START, 4.0),
            hand_over(START, START["red_cube"]),
            hand_over(RED_LEFT, RED_LEFT["red_cube"]),
            still(RED_LEFT),
            *after,
        ]
    )


MIX = (hand_over(MIXED, MIXED["blue_cube"]), still(MIXED, 4.0))


def recorded(cam, choices, reply, outcomes=("done", "done")):
    """Play a video to a lesson and return what it saved.

    ``choices`` are picked with the number keys, as soon as the window offers them.
    """
    saved, todo, picks = [], list(outcomes), list(choices)

    def perform(layout, goal):
        return Outcome(todo.pop(0))

    made = Lesson(cam.read, cam.show, cam.key, perform, lambda _: None, cam.clock)
    real_look, on_screen = made.look, []

    def look(lines, see):
        on_screen[:] = lines
        return real_look(lines, see)

    def key():
        offered = dict(re.findall(r"(\d) = (.+?)(?=   |$)", "   ".join(on_screen)))
        for number, option in offered.items():
            if picks and option == picks[0]:
                picks.pop(0)
                return ord(number)
        return 255

    made.save, made.look, made.key, made.ask = saved.append, look, key, reply
    with pytest.raises(KeyboardInterrupt):
        made.run()
    return saved


WANTS_LEFT = ("red", "left of", "blue")

# --- the keys never hold anything up --------------------------------------------------- #


@pytest.mark.parametrize("pressed", [(), ("red",), ("red", "left of")])
def test_a_move_counts_even_if_the_goal_was_not_or_only_half_written_down(pressed):
    """This once broke the program: it waited for the keys and ignored every move."""
    (lesson,) = recorded(one_move(*MIX), pressed, says(LEFT))
    assert [(a["job"], a["status"]) for a in lesson["arm"]] == [("copy", "done"), ("goal", "done")]
    assert lesson["learned"] == LEFT.to_dict()
    assert lesson["wanted"] is None and lesson["wanted_given"] is False


def test_watch_starts_without_asking_anything_in_the_terminal(monkeypatch, tmp_path):
    from taskmaster import observe, watch

    def no_questions(prompt=""):
        raise AssertionError("it asked something in the terminal")

    monkeypatch.chdir(tmp_path)
    evaluate.save_lesson(fake(1, LEFT, LEFT, 1))  # a second session, so somebody is known
    monkeypatch.setattr("builtins.input", no_questions)
    monkeypatch.setattr(observe, "open_webcam", lambda number: None)
    monkeypatch.setattr(watch.Lesson, "run", lambda self: self.save({"questions": 0}))
    assert cli.main(["watch"]) == 0
    assert cli.main(["watch", "--person", "2"]) == 0
    assert [r["person"] for r in evaluate.real_lessons()] == [1, 1, 2]


# --- what a lesson saves ------------------------------------------------------------- #


def test_a_lesson_saves_the_wanted_goal_the_learned_goal_the_questions_and_the_arm():
    (lesson,) = recorded(one_move(*MIX), WANTS_LEFT, says(LEFT))
    assert lesson["wanted"] == lesson["learned"] == LEFT.to_dict()
    assert lesson["questions"] >= 1
    assert lesson["finished"] is True
    assert lesson["arm_succeeded"] is True
    assert [(a["job"], a["status"]) for a in lesson["arm"]] == [("copy", "done"), ("goal", "done")]
    json.dumps(lesson)  # it can be written to the log


def test_the_robot_never_uses_the_goal_the_person_wrote_down():
    """Same move, same answers, different goal in mind: it must learn the same."""
    honest = recorded(one_move(), WANTS_LEFT, says(LEFT))[0]
    other = recorded(one_move(), ("red", "behind", "green"), says(LEFT))[0]
    unknown = recorded(one_move(), ("red", "something else"), says(LEFT))[0]
    assert honest["learned"] == other["learned"] == unknown["learned"] == LEFT.to_dict()
    assert honest["questions"] == other["questions"] == unknown["questions"]
    assert other["wanted"] == Goal("behind", "red_cube", "green_cube").to_dict()
    assert unknown["wanted"] is None and unknown["wanted_given"] is True


def test_that_exact_spot_means_where_the_person_put_it():
    (lesson,) = recorded(one_move(), ("red", "that exact spot"), says(LEFT))
    wanted = Goal.from_dict(lesson["wanted"])
    assert wanted.kind == "at_position"
    assert distance(wanted.spot, RED_LEFT["red_cube"]) < 0.01


def test_a_failed_arm_is_saved_as_a_failure():
    (lesson,) = recorded(one_move(*MIX), WANTS_LEFT, says(LEFT), ("done", "blocked"))
    assert lesson["arm_succeeded"] is False


def test_an_arm_that_had_nothing_to_do_did_not_succeed_or_fail():
    (lesson,) = recorded(one_move(), WANTS_LEFT, says(LEFT))
    assert lesson["arm_succeeded"] is None
    (lesson,) = recorded(one_move(*MIX), WANTS_LEFT, says(LEFT), ("done", "already_done"))
    assert lesson["arm_succeeded"] is None


def test_stopping_during_a_question_is_saved_as_unfinished():
    def quits(question):
        raise KeyboardInterrupt

    (lesson,) = recorded(one_move(), WANTS_LEFT, quits)
    assert lesson["finished"] is False
    assert lesson["learned"] is None


def test_not_finding_any_goal_is_a_finished_lesson_that_learned_nothing():
    (lesson,) = recorded(one_move(), WANTS_LEFT, lambda question: "unsure")
    assert lesson["finished"] is True
    assert lesson["learned"] is None


def test_looking_without_moving_anything_saves_nothing():
    assert recorded(PretendWebcam([still(START, 6.0)]), WANTS_LEFT, says(LEFT)) == []


def test_keys_that_are_not_offered_are_ignored():
    note = InMind(("red_cube", "blue_cube"))
    for key in (255, ord("x"), ord("0"), ord("3")):
        note.press(key)
    assert note.lines() == InMind(("red_cube", "blue_cube")).lines()
    note.press(ord("2"))
    assert "blue" in note.lines()[0]


# --- the log ---------------------------------------------------------------------------- #


def fake(person, wanted, learned, questions, finished=True, given=True):
    return {
        "person": person,
        "wanted": wanted and wanted.to_dict(),
        "wanted_given": given,
        "learned": learned and learned.to_dict(),
        "questions": questions,
        "finished": finished,
        "arm_succeeded": None,
        "arm": [],
    }


def test_lessons_are_added_and_never_replaced(tmp_path):
    assert evaluate.real_lessons(tmp_path) == []
    evaluate.save_lesson(fake(1, LEFT, LEFT, 1), tmp_path)
    evaluate.save_lesson(fake(2, LEFT, NEAR, 0), tmp_path)
    assert [r["person"] for r in evaluate.real_lessons(tmp_path)] == [1, 2]


@pytest.mark.parametrize("name", ["Ada", "0", "-1"])
def test_people_are_numbers_and_never_names(name, capsys):
    with pytest.raises(SystemExit):
        cli.main(["watch", "--person", name])
    assert "a number from 1" in capsys.readouterr().err


# --- what the README says ----------------------------------------------------------------- #


def test_the_report_counts_the_log(tmp_path):
    for lesson in (
        fake(1, LEFT, LEFT, 2),
        fake(1, LEFT, Goal("right_of", "blue_cube", "red_cube"), 1),  # the same thing
        fake(2, LEFT, NEAR, 0),
        fake(2, None, LEFT, 1),  # they wanted something it has no word for
        fake(3, SPOT, None, 2),  # it gave up
        fake(4, LEFT, None, 1, finished=False),  # they stopped, so it cannot be judged
    ):
        evaluate.save_lesson(lesson, tmp_path)
    report = evaluate.people_report(tmp_path)
    assert "| people | 3 |" in report
    assert "| lessons | 5 |" in report
    assert "| goal was right | 2/5 = 40.0%" in report
    assert "| questions per lesson, on average | 1.20 |" in report
    assert "1 more lesson was stopped" in report


def test_a_lesson_without_a_written_goal_counts_but_is_never_judged(tmp_path):
    evaluate.save_lesson(fake(1, LEFT, LEFT, 2), tmp_path)
    evaluate.save_lesson(fake(1, None, LEFT, 0, given=False), tmp_path)
    report = evaluate.people_report(tmp_path)
    assert "| lessons | 2 |" in report
    assert "| goal was right | 1/1 = 100.0%" in report
    assert "| questions per lesson, on average | 1.00 |" in report
    assert "In 1 of the 2 lessons" in report


def test_with_no_written_goals_at_all_nothing_is_said_about_being_right(tmp_path):
    evaluate.save_lesson(fake(1, None, LEFT, 1, given=False), tmp_path)
    report = evaluate.people_report(tmp_path)
    assert "| goal was right | not known |" in report and "%" not in report.split("\n\n")[0]


@pytest.mark.parametrize("lessons", [[], [fake(1, LEFT, None, 0, finished=False)]])
def test_without_finished_lessons_there_are_no_results(lessons, tmp_path):
    for lesson in lessons:
        evaluate.save_lesson(lesson, tmp_path)
    report = evaluate.people_report(tmp_path)
    assert "No finished lessons" in report
    assert "|" not in report and "%" not in report


def test_eval_report_fills_in_real_people_without_touching_the_words_around(tmp_path):
    for name in evaluate.EXPERIMENTS:
        records = evaluate.read_log(name, ROOT / "results")
        evaluate.write_log(name, records, tmp_path)
    evaluate.save_lesson(fake(1, LEFT, LEFT, 2), tmp_path)
    readme = tmp_path / "README.md"
    readme.write_text((ROOT / "README.md").read_text())
    assert evaluate.update_readme(readme, tmp_path)
    text = readme.read_text()
    assert text.count("## Results with real people") == 1
    assert "| goal was right | 1/1 = 100.0%" in text
    assert evaluate.readme_results(tmp_path) in text
    evaluate.update_readme(readme, tmp_path)
    assert readme.read_text() == text  # doing it again changes nothing


def test_real_people_stand_outside_the_simulated_results():
    text = (ROOT / "README.md").read_text()
    simulated = text.split(evaluate.README_START)[1].split(evaluate.README_END)[0]
    assert "Results with real people" not in simulated
    assert evaluate.PEOPLE_START not in simulated
    assert evaluate.PEOPLE_START in text and evaluate.PEOPLE_END in text


def test_the_simulated_results_say_that_they_are_simulated():
    findings = evaluate.methods_findings(ROOT / "results")
    first = findings.splitlines()[0]
    assert first.count("of simulated people") == 2
    assert "of people" not in findings
