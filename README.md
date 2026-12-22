# Taskmaster

A robot that learns what you want by watching you, and asks when it is not sure.

You rearrange coloured blocks. Taskmaster compares the table before and after, works
out what you were trying to do ("red is left of blue"), asks you a question if several
goals fit, and then a simulated Franka arm does the same thing from a different starting
layout.

**The question behind it:** how few demonstrations and questions does a machine need to
understand what a person wants?

> **The camera part is NOT YET TESTED ON A REAL CAMERA.** It has only been tested on
> drawn pictures. [WEBCAM_CHECKLIST.md](WEBCAM_CHECKLIST.md) explains how to test it.

## Results

Four ways of learning are compared, using a simulated person with a hidden goal:

- **copy position:** put the block exactly where the person last put it
- **best guess:** pick the most likely goal and never ask
- **always ask:** ask until the person has confirmed the goal
- **ask when unsure:** our method; ask only while several goals are plausible

<!-- results:start -->
**What we found**

- From ONE demonstration, guessing understood 58% [50, 66] of people. Asking when unsure understood 99% [95, 100], for 1.26 questions per person.
- Without any questions, matching that took 4 demonstrations.
- Asking when unsure needs fewer questions as it sees more: 1.26 per person after one demonstration, 0.46 after two, 0.13 after three. Always asking still costs 1.03 after three.
- Asking when unsure did not understand people better than always asking: 99% [95, 100] against 100% [97, 100] after one demonstration. What it saves is questions.
- Not asking has a price: our method was confident and wrong in 4 of 700 runs.
- The arm is not the bottleneck. Given the right goal, it failed on 2 of 140 tables.

Each cell is 140 simulated people (20 per goal type). Brackets are 95% Wilson intervals.

**Goal accuracy:** did it understand what the person wanted?

| method | 1 demo | 2 demos | 3 demos | 4 demos | 5 demos |
| --- | --- | --- | --- | --- | --- |
| copy position | 14% [9, 21] | 14% [9, 21] | 14% [9, 21] | 14% [9, 21] | 14% [9, 21] |
| best guess | 58% [50, 66] | 82% [75, 88] | 96% [92, 98] | 100% [97, 100] | 100% [97, 100] |
| always ask | 100% [97, 100] | 100% [97, 100] | 100% [97, 100] | 100% [97, 100] | 100% [97, 100] |
| ask when unsure | 99% [95, 100] | 99% [95, 100] | 100% [97, 100] | 100% [97, 100] | 100% [97, 100] |

**Task success:** was the person's real goal true on the new table afterwards?

| method | 1 demo | 2 demos | 3 demos | 4 demos | 5 demos |
| --- | --- | --- | --- | --- | --- |
| copy position | 31% [24, 39] | 30% [23, 38] | 33% [26, 41] | 29% [22, 37] | 33% [26, 41] |
| best guess | 61% [53, 69] | 84% [77, 89] | 96% [92, 98] | 99% [96, 100] | 99% [96, 100] |
| always ask | 99% [96, 100] | 99% [96, 100] | 99% [96, 100] | 99% [96, 100] | 99% [96, 100] |
| ask when unsure | 99% [95, 100] | 98% [94, 99] | 99% [96, 100] | 99% [96, 100] | 99% [96, 100] |

**Questions asked** per person, on average (with a 95% interval of the mean).

| method | 1 demo | 2 demos | 3 demos | 4 demos | 5 demos |
| --- | --- | --- | --- | --- | --- |
| copy position | 0.00 ±0.00 | 0.00 ±0.00 | 0.00 ±0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| best guess | 0.00 ±0.00 | 0.00 ±0.00 | 0.00 ±0.00 | 0.00 ±0.00 | 0.00 ±0.00 |
| always ask | 1.30 ±0.08 | 1.04 ±0.03 | 1.03 ±0.03 | 1.01 ±0.01 | 1.00 ±0.00 |
| ask when unsure | 1.26 ±0.09 | 0.46 ±0.09 | 0.13 ±0.06 | 0.04 ±0.03 | 0.01 ±0.01 |

**What happened to each run,** all numbers of demonstrations together. A lucky wrong goal misunderstood the person but satisfied them by chance.

| method | success | right goal, arm failed | wrong goal, lucky | wrong goal | no goal | total |
| --- | --- | --- | --- | --- | --- | --- |
| copy position | 99 | 1 | 119 | 481 | 0 | 700 |
| best guess | 607 | 4 | 9 | 80 | 0 | 700 |
| always ask | 695 | 5 | 0 | 0 | 0 | 700 |
| ask when unsure | 691 | 5 | 1 | 3 | 0 | 700 |

**Goal accuracy by goal type** with one demonstration.

| goal type | copy position | best guess | always ask | ask when unsure |
| --- | --- | --- | --- | --- |
| left_of | 0/20 | 5/20 | 20/20 | 19/20 |
| right_of | 0/20 | 11/20 | 20/20 | 20/20 |
| behind | 0/20 | 14/20 | 20/20 | 20/20 |
| in_front_of | 0/20 | 16/20 | 20/20 | 20/20 |
| near | 0/20 | 14/20 | 20/20 | 19/20 |
| in_bowl | 0/20 | 20/20 | 20/20 | 20/20 |
| at_position | 20/20 | 1/20 | 20/20 | 20/20 |

![Goal accuracy, task success and questions by method](results/methods.png)

**The parts on their own**

| what | success | rate [95% Wilson interval] |
| --- | --- | --- |
| lang2act's four relations, unchanged | 75/80 | 93.8% [86.2, 97.3] |
| one demonstration, questions, then the arm | 138/140 | 98.6% [94.9, 99.6] |
| the same, seeing only drawn pictures | 70/70 | 100.0% [94.8, 100.0] |

**Camera, on 200 drawn pictures (not a real camera):** found 800 of 800 objects; median error 1.7 mm, 95% within 6.1 mm, worst 10.4 mm.
<!-- results:end -->

Every number in this section is computed from the logs in [`results/`](results/) by
`taskmaster eval report`. More tables, and every failure with
its reason, are in [results/REPORT.md](results/REPORT.md).

## Install

You need Linux, Python 3.10 or newer and git. No graphics card is needed. The first
three steps need the internet (about 1 GB of disk space); after that everything runs
offline.

```bash
git submodule update --init third_party/lang2act
./scripts/fetch_panda.sh
python3 -m venv .venv
.venv/bin/pip install -e third_party/lang2act
.venv/bin/pip install -e ".[dev]"
source .venv/bin/activate
```

`lang2act` is the earlier project that controls the arm. It must be installed with `-e`,
because it looks for the robot model relative to its own folder. `fetch_panda.sh`
downloads only that model, not the very large collection it belongs to.

Tested on Ubuntu 26.04 with Python 3.14. On 3.12 only the inference and question tests and
one arm run were tried. Python 3.10 is set up in the CI file but has not been run yet.

## Try it

**1. Teach it something.** A pretend person acts out a goal and answers the questions:

```bash
taskmaster teach --simulate behind --demos 1 --seed 5
```

Add `--interactive` to answer the questions yourself. More `--demos` means fewer
questions.

**2. Let the arm do it** on a table it has not seen:

```bash
taskmaster run
```

Add `--viewer` to watch the arm in a window, or `--seed 3` for another table.

**3. Teach it from pictures.** These two example pictures are drawings; several goals fit
them, so it will ask you:

```bash
taskmaster teach --images examples/before.jpg examples/after.jpg
taskmaster run --images examples/table.jpg
```

If you answer "that exact spot", the arm reports `blocked`: on the new table another block
is in the way there. That is the intended behaviour.

**4. Use a webcam** (not yet tested on a real one, see
[the checklist](WEBCAM_CHECKLIST.md)):

```bash
taskmaster markers
taskmaster teach --camera 0 --demos 2
taskmaster run --camera 0
```

`markers` writes a PDF to print, with instructions on it. In the window, SPACE takes a
picture and q quits.

**Whose left?** Always the **robot's** left. It stands at the edge between markers 0 and
1. If you sit opposite it, its left is your right. The window shows an arrow.

## Reproduce the results

```bash
taskmaster eval report
```

rebuilds every table and chart, and the results section above, from the logs. To run
the experiments again as well (about 9 minutes on a 2-core laptop; the same seeds give the
same runs):

```bash
taskmaster eval all
```

`taskmaster eval relations`, `acting`, `camera` or `methods` runs just one. Add
`--seeds 2 --out runs` for a quick try that leaves the real logs alone.

## How it works

```
 picture ──observe.py──> layout ──┐
                                  ├─infer.py──> goals that fit ──ask.py──> one goal
 picture ──observe.py──> layout ──┘                                           │
                                  the arm <──lang2act── plan <──act.py────────┘
```

| File | Job |
| --- | --- |
| [observe.py](src/taskmaster/observe.py) | camera picture to block positions |
| [goals.py](src/taskmaster/goals.py) | what each goal means, and whether a layout satisfies it |
| [infer.py](src/taskmaster/infer.py) | demonstrations to a ranked list of goals that fit |
| [ask.py](src/taskmaster/ask.py) | whether to ask, and which question teaches the most |
| [act.py](src/taskmaster/act.py) | goal to a free, reachable spot, to a checked plan, to the arm |
| [evaluate.py](src/taskmaster/evaluate.py) | the simulated person, the experiments, the tables |
| [synthetic.py](src/taskmaster/synthetic.py) | draws the pretend pictures used for testing |

There is no machine learning and no language model. The central idea of `infer.py`: the
fewer places a goal would have allowed, the more convincing it is that the block landed
in one of them. The central idea of `ask.py`: the best question is the one whose answer
is hardest to predict.

Goals: left of, right of, behind, in front of, near, in the bowl, at a position.

## Limitations

- **The people are simulated.** They answer every question truthfully, never say "I don't
  know", and place blocks evenly at random wherever their goal allows, which is exactly
  what the inference assumes. Real people are untidier, so expect worse results. It also
  means "always ask" is close to perfect by design.
- **The camera is untested in reality.** The drawings have no reflections, patterned
  tables, hands or strong lens distortion.
- **The arm is simulated.** Nothing here has moved a real robot.
- **One goal at a time**, from a list of seven kinds, about one block. "Red left of blue
  AND green in the bowl" cannot be learned.
- **It can be confident and wrong.** If one goal fits a demonstration far better than the
  rest, it does not ask, even when the person meant something else.
- **Small world:** three 4 cm blocks, one of each colour, on a 28 x 64 cm area. How a block
  is turned is not detected from pictures.
- The arm does not move other blocks out of the way. It reports `blocked` instead.

## Development

```bash
pytest -n 3
ruff check . && ruff format --check .
```

[PROGRESS.md](PROGRESS.md) is the diary: what each phase built, its real output, decisions
and known problems. [CLAUDE.md](CLAUDE.md) holds the working rules.
