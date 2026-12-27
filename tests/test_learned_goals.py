"""ML4: an arrangement that was learned works like any other goal, up to the arm."""

import numpy as np
import pytest
from test_arrange import moves
from test_people import fake
from test_watch import (
    START,
    PretendWebcam,
    RealArm,
    hand_over,
    moved,
    once,
    play,
    scene,
    still,
)

from taskmaster import act, cli, evaluate
from taskmaster.arrange import other_two, train
from taskmaster.ask import Decision, Dialogue, _topic_question, best_question
from taskmaster.goals import ARRANGEMENT, BOWL, Goal, distance, satisfied
from taskmaster.infer import Demonstration, infer
from taskmaster.shapes import off_by, show_once
from taskmaster.watch import InMind, Move, Talk

LINE = Goal(ARRANGEMENT, "red_cube", shape="line")
A, B = (0.45, -0.10), (0.49, 0.04)
AWAY = {"red_cube": (0.58, -0.22), "green_cube": A, "blue_cube": B}
AT_THE_END = {**AWAY, "red_cube": (0.525, 0.163)}  # on the line, past blue


@pytest.fixture(scope="module")
def learned():
    return {name: train(moves(name, 10)) for name in ("line", "middle", "corner")}


def miss(shape, table, subject="red_cube"):
    return off_by(shape, np.array([table[subject]]), *other_two(table, subject))[0]


# --- the goal itself --- #


def test_a_learned_goal_can_be_said_and_saved():
    assert str(LINE) == "red making a line with the others"
    assert str(Goal(ARRANGEMENT, "red_cube", shape="middle")) == "red in the middle of the others"
    assert Goal.from_dict(LINE.to_dict()) == LINE
    assert "shape" not in Goal("near", "red_cube", "blue_cube").to_dict()  # old logs stay valid


@pytest.mark.parametrize("wrong", [{"kind": ARRANGEMENT}, {"kind": "in_bowl", "shape": "line"}])
def test_shape_and_kind_must_go_together(wrong):
    with pytest.raises(ValueError, match="do not go together"):
        Goal(subject="red_cube", **wrong)


def test_no_rule_pretends_to_know_a_learned_goal():
    with pytest.raises(ValueError, match="learned model"):
        satisfied(LINE, AWAY)


# --- guessing and asking --- #


def test_a_line_is_among_the_guesses_and_competes_by_bayes_rule(learned):
    demo = Demonstration(AWAY, AT_THE_END)
    plain, more = infer([demo]), infer([demo], {"line": learned["line"]})
    assert LINE in more.goals and LINE not in plain.goals
    chance = {r.goal: r.probability for r in more.ranked}
    # The seven rules keep their order and their odds among each other.
    rest = 1 - chance[LINE]
    assert [g for g in more.goals if g != LINE] == plain.goals
    for r in plain.ranked:
        assert chance[r.goal] / rest == pytest.approx(r.probability)
    spot = Goal("at_position", "red_cube", spot=AT_THE_END["red_cube"])
    # The exact spot scores 1, so the odds against it are what the model said.
    assert chance[LINE] / chance[spot] == pytest.approx(learned["line"].times_chance(demo))


def test_a_move_that_breaks_the_line_is_not_explained_by_a_line(learned):
    assert LINE not in infer([Demonstration(AT_THE_END, AWAY)], learned).goals


def test_two_things_moved_or_only_two_things_there_means_no_arrangement(learned):
    both = {**AT_THE_END, "green_cube": (0.36, -0.28)}
    pair = [{n: t[n] for n in ("red_cube", "blue_cube")} for t in (AWAY, AT_THE_END)]
    for demo in (Demonstration(AWAY, both), Demonstration(*pair)):
        assert all(g.kind != ARRANGEMENT for g in infer([demo], learned).goals)


def test_it_finds_the_taught_shape_on_unseen_moves(learned):
    """After honest answers it should nearly always end up with the shape that was meant."""
    right = []
    for shape in learned:
        rng = np.random.default_rng([31, len(shape)])
        for _ in range(15):
            demo = show_once(shape, rng)
            goal = Goal(ARRANGEMENT, demo.moved()[0], shape=shape)
            right.append(goal in [r.goal for r in Dialogue(infer([demo], learned)).plausible()])
    assert np.mean(right) >= 0.9


def test_the_questions_are_proper_sentences(learned):
    ranked = infer([Demonstration(AWAY, AT_THE_END)], {"line": learned["line"]}).ranked
    pair = [r for r in ranked if r.goal.kind in (ARRANGEMENT, "at_position")]
    question = best_question(pair, pair, set())
    assert "making a line with the others" in question.text and question.text.count("red") == 1
    topic = _topic_question(("red_cube", "blue_cube"), ("red_cube", "others"))
    assert "or the shape red makes with the others?" in topic.text
    assert topic.options[1].covers(LINE)


# --- the arm --- #


def do(learned, table, goal=LINE):
    robot = evaluate.shared_robot()
    act.set_layout(robot, {BOWL: (0.0, 0.42), **table})
    before = act.read_layout(robot)
    outcome = act.achieve(robot, Decision("clear", goal=goal), learned=learned)
    return outcome, before, act.read_layout(robot)


@pytest.mark.parametrize("shape", ["line", "middle", "corner"])
def test_the_arm_makes_it_on_new_tables(shape, learned):
    rng, made = np.random.default_rng([77, len(shape)]), []
    while len(made) < 10:
        table = {n: tuple(rng.uniform((0.36, -0.28), (0.60, 0.28))) for n in AWAY}
        a, b = other_two(table, "red_cube")
        apart = min(
            distance(p, q) for p, q in ((a, b), (table["red_cube"], a), (table["red_cube"], b))
        )
        if apart < (0.18 if shape == "middle" else 0.09) or miss(shape, table) < 0.03:
            continue  # no room for the arm, or nothing to do
        outcome, before, after = do(learned, table, Goal(ARRANGEMENT, "red_cube", shape=shape))
        assert all(distance(before[n], after[n]) < 0.002 for n in ("green_cube", "blue_cube"))
        made.append(outcome.status == "done" and miss(shape, after) <= 0.02)
    assert np.mean(made) >= 0.9


def test_what_is_there_already_is_left_alone(learned):
    middle = {
        **AWAY,
        "green_cube": (0.45, -0.12),
        "blue_cube": (0.45, 0.12),
        "red_cube": (0.45, 0.0),
    }
    outcome, before, after = do(learned, middle)
    assert outcome.status == "already_done" and "red making a line" in outcome.reason
    assert before == after


def test_without_room_it_says_blocked_and_does_not_move(learned):
    close = {**AWAY, "green_cube": (0.45, -0.05), "blue_cube": (0.45, 0.05)}
    outcome, before, after = do(learned, close, Goal(ARRANGEMENT, "red_cube", shape="middle"))
    assert outcome.status == "blocked" and before == after


def test_a_shape_nobody_taught_is_refused(learned):
    outcome, before, after = do({}, AWAY)
    assert outcome.status == "not_clear" and "line" in outcome.reason and before == after


# --- the whole thing at the (drawn) webcam --- #

#: The bowl is far from where red goes: next to its rim there is no room for the gripper,
#: which is a known limit of the arm (PROGRESS.md) and not what is tested here.
START = {**START, BOWL: (0.58, 0.24)}
IN_LINE = moved(START, "red_cube", (0.42, 0.08))  # on the line past blue


def says_line(question):
    for number, option in enumerate(question.options):
        if option.covers(LINE):
            return number
    return "neither"


def test_show_a_line_mix_and_press_g(learned):
    """The hands show it once, the things are mixed, and the arm makes a line by itself."""
    mixed = {
        **START,
        "red_cube": (0.42, -0.22),
        "green_cube": (0.42, 0.04),
        "blue_cube": (0.54, 0.0),
    }
    cam = PretendWebcam(
        [
            still(START),
            *scene(START, IN_LINE, "red_cube"),
            hand_over(mixed, (0.48, 0.0)),
            still(mixed),
        ]
    )
    models = {"line": learned["line"]}
    arm, saved = RealArm(learned=models), []
    g = once(lambda: len(arm.matched) == 2)
    said = play(cam, arm, says_line, g, save=saved.append, learned=models)
    assert miss("line", IN_LINE) < 0.01 and miss("line", mixed) > 0.05
    assert arm.done == [LINE], said
    assert miss("line", arm.tables[-1]) <= 0.02
    (lesson,) = saved
    assert Goal.from_dict(lesson["learned"]) == LINE
    assert lesson["arm"][-1]["table"] == arm.tables[-1]


def test_without_a_model_watch_knows_only_the_seven(learned):
    move = Move(Demonstration(START, IN_LINE), InMind(list(START)), lambda _: None)
    assert all(r.goal.kind != ARRANGEMENT for r in move.dialogue.remaining)


# --- y and n --- #


def a_move(goal, answered=False):
    move = Move(Demonstration(START, IN_LINE), InMind(list(START)), lambda _: None)
    move.decision = Decision("clear", goal=goal)
    move.dialogue.questions_asked = int(answered)
    return move


NEAR = Goal("near", "green_cube", "blue_cube")


def test_y_keeps_a_goal_while_the_things_are_mixed_one_by_one():
    line, guess = a_move(LINE), a_move(NEAR)
    assert Talk(guess, line, InMind(list(START))).taught is guess  # not confirmed: replaced
    talk = Talk(line, None, InMind(list(START)))
    assert any("y = yes" in text for text in talk.lines())
    talk.press(ord("y"))
    assert Talk(guess, line, InMind(list(START))).taught is line
    assert not any("y = yes" in text for text in talk.lines())  # asked only once


def test_n_forgets_the_goal():
    line = a_move(LINE)
    talk = Talk(line, None, InMind(list(START)))
    talk.press(ord("n"))
    assert talk.taught is None and line.is_a_lesson


def test_after_the_robot_did_it_y_or_n_says_if_it_was_right():
    for key, meant in (("y", True), ("n", False)):
        line = a_move(LINE, answered=True)
        line.did("copy", act.Outcome("done"))
        talk = Talk(None, line, InMind(list(START)))
        line.did("goal", act.Outcome("done"), AT_THE_END)
        talk.judging = True
        assert "Is that what you meant" in talk.lines()[0]
        talk.press(ord(key))
        assert line.record["arm"][-1]["meant"] is meant and not talk.judging
        assert (talk.taught is line) is meant


def test_n_still_means_neither_while_a_question_is_open():
    last = Move(Demonstration(START, IN_LINE), InMind(list(START)), lambda _: None)
    assert last.decision.question is not None
    talk = Talk(last, a_move(LINE), InMind(list(START)))
    talk.press(ord("n"))
    assert last.dialogue.questions_asked == 1


# --- writing it down, and the report --- #


def test_a_taught_shape_can_be_written_down_first():
    names = ["red_cube", "green_cube", "blue_cube"]
    note = InMind(names, ["line", "corner"])
    note.press(ord("1"))
    place = note.lines()[1].split(" = in a shape I taught")[0][-1]
    note.press(ord(place))
    assert not note.given and note.lines()[1] == "1 = line   2 = corner"
    note.press(ord("1"))
    assert note.goal(Demonstration(START, IN_LINE)) == LINE
    assert "shape" not in " ".join(InMind(names).lines())


def test_the_report_measures_the_tables_and_leaves_out_those_with_nothing_to_do(tmp_path):
    def entry(table, status="done", **more):
        return {"job": "goal", "status": status, "reason": "", "table": table, **more}

    lesson = fake(1, LINE, LINE, 1)
    lesson["arm"] = [
        {"job": "copy", "status": "done", "reason": ""},
        entry(AT_THE_END, meant=True),
        entry(AWAY, meant=False),  # the arm was happy, but this is no line
        entry(AWAY, "blocked"),
        entry(AT_THE_END, "already_done"),
    ]
    evaluate.save_lesson(lesson, tmp_path)
    assert "| line | 1/3 = 33.3%" in evaluate.arrangements_report(tmp_path)
    assert "| 1 of 2 |" in evaluate.people_report(tmp_path)
    silent = {**lesson, "arm": [entry(AT_THE_END)]}
    evaluate.save_lesson(silent, tmp_path / "silent")
    assert "0 of 0" not in evaluate.arrangements_report(tmp_path / "silent")
    evaluate.save_lesson(fake(1, NEAR, NEAR, 1), tmp_path / "other")
    assert evaluate.arrangements_report(tmp_path / "other") == ""


def test_watch_stops_with_a_hint_if_the_model_is_from_an_older_version(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "results" / "arrangements" / "model.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"line": {"moves": 1, "weights": {"colour": 1.0}}}')
    assert cli.main(["watch"]) == 1
    assert "taskmaster learn" in capsys.readouterr().out
