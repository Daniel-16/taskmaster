"""Phase 2 gate: ask only when unsure, ask well, and never act on a guess."""

import numpy as np
import pytest

from taskmaster.ask import Dialogue, Question, best_question, converse, surprise
from taskmaster.evaluate import SimulatedUser, random_goal
from taskmaster.goals import KINDS, Goal, same_goal
from taskmaster.infer import Inference, RankedGoal, infer

LEFT = Goal("left_of", "red_cube", "blue_cube")
NEAR = Goal("near", "red_cube", "blue_cube")
GREEN = Goal("behind", "red_cube", "green_cube")
SPOT = Goal("at_position", "red_cube", spot=(0.5, 0.0))


def believing(*pairs) -> Inference:
    return Inference(tuple(RankedGoal(goal, p) for goal, p in pairs))


def goals(dialogue: Dialogue) -> list[Goal]:
    return [r.goal for r in dialogue.remaining]


# --- gate: asks when unsure, stays quiet when sure ---------------------------- #


def test_gate_asks_when_two_goals_are_plausible():
    decision = Dialogue(believing((LEFT, 0.6), (NEAR, 0.4))).decide()
    assert decision.status == "ask"
    assert decision.goal is None
    assert decision.question.text == "Did you want red left of blue, or just close to it?"


@pytest.mark.parametrize("belief", [[(LEFT, 1.0)], [(LEFT, 0.97), (NEAR, 0.03)]])
def test_gate_does_not_ask_when_only_one_goal_is_plausible(belief):
    decision = Dialogue(believing(*belief)).decide()
    assert decision.status == "clear"
    assert decision.goal == LEFT


# --- gate: each answer narrows the goals correctly ----------------------------- #


@pytest.mark.parametrize("answer, wanted", [(0, LEFT), (1, NEAR)])
def test_gate_picking_a_goal_settles_it(answer, wanted):
    dialogue = Dialogue(believing((LEFT, 0.6), (NEAR, 0.4)))
    dialogue.decide()
    dialogue.answer(answer)
    assert goals(dialogue) == [wanted]
    assert dialogue.decide().goal == wanted
    assert dialogue.questions_asked == 1


def test_gate_a_topic_answer_keeps_only_that_topic():
    # Four goals about blue against one spot: the topic is the best first cut.
    kinds = ("left_of", "near")
    belief = [(Goal(k, "red_cube", "blue_cube"), 0.25) for k in kinds]
    belief += [(Goal(k, "red_cube", "green_cube"), 0.25) for k in kinds]
    dialogue = Dialogue(believing(*belief))
    question = next(
        q for q in _all_questions(dialogue) if q.options[0].topic == ("red_cube", "blue_cube")
    )
    dialogue._current = question
    dialogue.answer(0)
    assert {g.reference for g in goals(dialogue)} == {"blue_cube"}
    assert sum(r.probability for r in dialogue.remaining) == pytest.approx(1)


def _all_questions(dialogue: Dialogue) -> list[Question]:
    from taskmaster.ask import _possible_questions

    return _possible_questions(dialogue.plausible())


def test_the_best_question_is_the_least_predictable_one():
    belief = believing((LEFT, 0.45), (GREEN, 0.45), (NEAR, 0.05), (SPOT, 0.05)).ranked
    chosen = best_question(belief, belief, set())
    assert surprise(chosen, belief) == max(
        surprise(q, belief) for q in _all_questions(Dialogue(Inference(belief)))
    )
    # It splits the two front-runners rather than quibbling about an outsider.
    assert chosen.options[0].covers(LEFT) != chosen.options[0].covers(GREEN)


# --- gate: "neither" and "I don't know" ---------------------------------------- #


def test_gate_neither_removes_both_and_confirms_what_is_left():
    dialogue = Dialogue(believing((LEFT, 0.5), (NEAR, 0.45), (SPOT, 0.05)))
    dialogue.decide()
    dialogue.answer("neither")
    assert goals(dialogue) == [SPOT]
    follow_up = dialogue.decide()  # our favourites were wrong, so check the leftover
    assert follow_up.status == "ask"
    assert len(follow_up.question.options) == 1
    dialogue.answer(0)
    assert dialogue.decide().goal == SPOT


def test_gate_neither_with_nothing_left_asks_for_a_new_demonstration():
    dialogue = Dialogue(believing((LEFT, 0.6), (NEAR, 0.4)))
    dialogue.decide()
    dialogue.answer("neither")
    decision = dialogue.decide()
    assert decision.status == "stuck" and decision.goal is None
    assert "show me" in decision.reason


def test_gate_dont_know_rules_nothing_out_and_never_repeats_a_question():
    dialogue = Dialogue(believing((LEFT, 0.4), (GREEN, 0.3), (SPOT, 0.3)))
    first = dialogue.decide().question
    dialogue.answer("unsure")
    assert goals(dialogue) == [LEFT, GREEN, SPOT]
    second = dialogue.decide()
    assert second.status == "ask" and second.question != first
    dialogue.answer("unsure")
    assert dialogue.decide().status == "stuck"  # stop pestering them


def test_answers_that_make_no_sense_are_refused():
    dialogue = Dialogue(believing((LEFT, 0.6), (NEAR, 0.4)))
    with pytest.raises(ValueError):
        dialogue.answer(0)  # nothing was asked yet
    dialogue.decide()
    with pytest.raises(ValueError):
        dialogue.answer(5)


# --- gate: no goal is released until it is clear or confirmed ------------------- #


@pytest.mark.parametrize("kind", KINDS)
def test_gate_conversations_end_with_the_right_goal(kind):
    """Random people, one demonstration. While a question is open there is no goal
    to act on. Phase 3 also checks this with the real simulated arm."""
    for seed in range(40):
        rng = np.random.default_rng(seed)
        goal = random_goal(kind, rng)
        person = SimulatedUser(goal, rng)
        dialogue = Dialogue(infer([person.demonstrate()]))
        while (decision := dialogue.decide()).status == "ask":
            assert decision.goal is None
            dialogue.answer(person.answer(decision.question))
        assert decision.status == "clear", f"seed {seed}: {decision.reason}"
        # With one demonstration a confident wrong guess is possible, but a goal
        # the person picked out themselves must be the right one.
        if dialogue.questions_asked:
            assert same_goal(decision.goal, goal), f"seed {seed}"


def test_nothing_to_go_on_is_stuck_not_a_guess():
    for policy in ("when_unsure", "always", "never"):
        decision = converse(Dialogue(Inference(()), policy), lambda q: 0)
        assert decision.status == "stuck" and decision.goal is None


# --- the other two policies, needed as comparisons in Phase 5 ------------------- #


def test_always_confirms_even_a_sure_thing_and_never_stays_silent():
    dialogue = Dialogue(believing((LEFT, 1.0)), policy="always")
    assert dialogue.decide().status == "ask"
    dialogue.answer(0)
    assert dialogue.decide().goal == LEFT


def test_never_takes_the_top_goal():
    decision = Dialogue(believing((LEFT, 0.51), (NEAR, 0.49)), policy="never").decide()
    assert decision.status == "clear" and decision.goal == LEFT
