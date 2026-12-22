# Taskmaster: rules for anyone (or any AI) working here

Taskmaster is a robot that learns what a person wants by watching them. A person
rearranges coloured blocks; the system compares before and after, infers the
goal, asks if several goals fit, then a simulated Franka arm achieves it from a
different layout.

**Research question:** how few demonstrations and questions does a machine need
to understand what a person wants?

**Starting a session:** read PROGRESS.md and continue from the first phase that
has not passed. The owner is a full-stack developer who is new to robotics and
computer vision, so explain things for a beginner.

## Constraints
- Ubuntu laptop, no GPU. No model training, no paid API, offline once installed.
- Goal inference is plain, readable code, never an LLM call.
- Python 3.10+, type hints, pytest, ruff. Few dependencies.
- `third_party/lang2act` is a pinned submodule. NEVER edit files inside it;
  extend it from this repo (for example by subclassing `Skills`). Install it with
  `pip install -e third_party/lang2act`: a non-editable install cannot find
  panda.xml. Reuse Robot, SceneConfig, Skills, Executor, validate_plan, wilson.
- Frame: +x is away from the robot base, +y is the ROBOT'S left.

## Layout (src/taskmaster/)
observe.py (image -> positions), goals.py (goal types and checks), infer.py
(demonstrations -> ranked goals), ask.py (whether and what to ask), act.py (goal
-> plan -> arm), evaluate.py (experiments, simulated user), cli.py.
Goals: left_of, right_of, behind, in_front_of, near, in_bowl, at_position.

## The loop for every phase
1. Short plan in PROGRESS.md.
2. Tests for the gate, then build until they pass.
3. Run the phase's real command, read the output, check it makes sense.
4. Run ruff and the FULL test suite.
5. On failure, fix the cause and repeat from 3.
6. PROGRESS.md: what was built in simple terms, exact command, real output,
   known problems, 3 questions the owner should be able to answer.
7. Commit locally, continue. Never start a phase while an earlier gate fails.

## Hard rules
- Never invent, estimate or hardcode a result. Every number in the README comes
  from a logged run in results/.
- Never pass a gate by weakening or skipping a test, lowering a threshold, or
  special-casing the test data.
- Never say something works unless you ran it and saw it work.
- No features outside the phases. Put ideas in PROGRESS.md.
- Never push to GitHub. The owner does that.
- For small decisions choose the simplest option and record it in PROGRESS.md.
- Stop and ask only if a gate still fails after 3 genuinely different fixes; or
  the goal, a gate or the submodule would have to change; or you need a password,
  a payment, sudo, or to delete something you did not make.

## Commands
    .venv/bin/python -m pytest -n 3
    .venv/bin/ruff check . && .venv/bin/ruff format --check .
