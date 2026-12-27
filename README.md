# Taskmaster

A robot that learns what you want by watching you, and asks when it is not sure.

You move small everyday objects with your hands while a webcam watches. A simulated Franka arm
copies you, move after move. Taskmaster also works out what you were trying to do ("red is
left of blue"), asks you a question if several goals fit, and can then do that again after you
have mixed them up.

**The question behind it:** how few demonstrations and questions does a machine need to
understand what a person wants?

## Results

Four ways of learning are compared, using **simulated people**, each with a hidden goal:

- **copy position:** put the block exactly where the person last put it
- **best guess:** pick the most likely goal and never ask
- **always ask:** ask until the person has confirmed the goal
- **ask when unsure:** our method; ask only while several goals are plausible

<!-- results:start -->
**What we found, with simulated people**

- From ONE demonstration, guessing understood 58% [50, 66] of simulated people. Asking when unsure understood 99% [95, 100] of simulated people, for 1.26 questions per person.
- Without any questions, matching that took 4 demonstrations.
- Asking when unsure needs fewer questions as it sees more: 1.26 per person after one demonstration, 0.46 after two, 0.13 after three. Always asking still costs 1.03 after three.
- Asking when unsure did not understand simulated people better than always asking: 99% [95, 100] against 100% [97, 100] after one demonstration. What it saves is questions.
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

## Results with real people

The results above are about simulated people. This section is about real ones, sitting at a
real webcam. Before moving anything, a person can write down the goal they have in mind. The
program does not use it to learn; it is only compared with what was learned. Lessons without a
written goal are counted, but not judged.

<!-- people:start -->
| with real people | result |
| --- | --- |
| people | 1 |
| lessons | 1 |
| goal was right | not known |
| questions per lesson, on average | 0.00 |

In 1 of the 1 lessons the person did not write down their goal first, so nobody can say whether it was right.

3 more lessons were stopped by the person before the program had settled on a goal, and cannot be judged.

Arrangements that a person had taught, made by the simulated arm:

| arrangement | right, within 2 cm | the person said yes |
| --- | --- | --- |
| line | 2/2 = 100.0% [34.2, 100.0] | never asked or not answered |
<!-- people:end -->

`taskmaster watch` saves lessons in `results/real_people/runs.jsonl`: a number instead of
a name, the goal in mind, the goal learned, the questions asked, how the arm did, and where the
things were. No pictures are saved. A lesson is a move that the person said something about: they
wrote down their goal, answered a question, or pressed g, y or n. Moves that were only copied are
not saved. `taskmaster eval report` fills in this section from that log.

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

## Use it: let it watch you

You need a webcam and things you have at home:

- **one blank A4 sheet**, lying on its side (long edge towards the camera) on a table that is
  coloured or darker than the paper, with no other paper touching it
- **any three small things**, such as three bottle caps of different colours

A laptop's own camera will do: tilt the screen until it sees the paper's far edge and its left
and right side, with some table next to them. The near edge may be out of view. The edges tell
the program where things are. [WEBCAM_CHECKLIST.md](WEBCAM_CHECKLIST.md) goes through the
setup step by step. Then:

```bash
taskmaster watch
```

1. **Put your three things on the paper**, not touching, and take your hands away. It
   remembers what each looks like and names it by its colour. The robot's window opens, with
   its blocks laid out like your things. You do this once.
2. **Move one of them**, then take your hand away. The robot notices by itself, and **moves the
   same block to the same place**. The others stay where they are.
3. **Move another one**, and it follows again, for as long as you like. It never starts over.
   If you move several at once, it copies them one after the other.

That is all you need. No key has to be pressed. If you want it to learn what you *mean*:

- After a move that could mean several things, it shows a question. Answer with one key, or
  ignore it and go on moving things.
- Once it knows what you meant, **mix the things up and press g**. The robot does it on its
  table as it is then. As soon as you move something again, it goes back to copying your table
  exactly.
- If it guessed right without asking, press y before you mix. Then later moves cannot replace the
  goal. n makes it forget a wrong one. After g, y and n say whether the robot did what you meant.
- Before a move you can write down what you have in mind with the number keys. This is only for
  the record (see [Results with real people](#results-with-real-people)); the robot is not told.

In the window, t starts again and q stops. Lessons are saved as person 1. For somebody else,
add `--person 2`, and so on: numbers, no names.

**Good things to use:** 2 to 5 cm wide, each with its own colour. Bottle caps, fruit, a
matchbox, a lip balm, a small toy. Avoid white things (they vanish on the paper), grey ones
(they look like shadows), glass and shiny metal. If two things look too much
alike, it says so and asks for another.

It does not follow your fingers. While your hand hides something it waits, and compares the
table before and after. Add `--camera 1` if you have more than one webcam. If you
have a printer, `taskmaster markers` makes markers to use instead of the paper
(`taskmaster watch --markers`), and `--cubes` is for red, green and blue 4 cm cubes.

## Teach it a new arrangement

The seven goals that `watch` knows are written in code. This part **learns** new ones, such as
"in a line", from moves you show it. The robot can then make them on tables it has never seen.

**1. Show it.**

```bash
taskmaster show line
```

uses the same setup as `watch`, but only records. Start with the three things NOT in a line.

1. Put **one** of them in a line with the other two, and take your hand away. Wait for "Saved
   move".
2. Mix them up, so that they are not in a line any more. Wait for "New table". Back to 1.

It learns from the one move after the mix, so do not make the line while mixing. Vary the
direction, the distances, and whether the thing goes between the others or at the end. In the
window, u removes the last move and q stops. Any name works: `line`, `middle`, `corner`, or your
own.

**2. Train.**

```bash
taskmaster learn
```

trains on those moves within seconds, and shows which features matter most. Moves recorded with
`taskmaster show line --test` are kept apart, to test with later. Record them in another
session, best on another day. The moves and the learned weights are in `results/arrangements/`.

**3. Let the robot do it.** Start `taskmaster watch`. It says which arrangements it knows.

1. Put one thing in a line with the others. The robot copies you. If it asks, answer "making a
   line with the others". If it guessed that by itself, press y.
2. Mix the things up, and wait until the robot has copied that.
3. Press g. The robot moves the same thing as you did, and makes the line on this new table.
4. Press y or n: was that what you meant? Then mix again and press g again, as often as you like.

If there is no room for the arrangement, it says `blocked` and leaves everything where it is.

**How it learns.** Every free spot on the table is described by a few numbers, such as its
distance from the line through the other two things. Training finds the weights that make the
spots you chose more probable than all the spots you did not choose. This is maximum-entropy
inverse reinforcement learning with one step, also called softmax regression. With a simulated
teacher it is compared with a small neural network in
[results/REPORT.md](results/REPORT.md), including a shape it cannot learn well.

### Results with real moves

<!-- owner:start -->
One real person, one webcam. The test moves were recorded in a separate session and never used for training. **Best spot** is within 2 cm of the shape, measured with the positions the camera saw.

#### line: 13 moves to train on, 11 to test

Trained on the first moves, in the order they were recorded:

| learner | 1 move | 2 moves | 3 moves | 5 moves | 10 moves |
| --- | --- | --- | --- | --- | --- |
| our model | 9/11 | 11/11 | 11/11 | 11/11 | 11/11 |
| neural network | 5/11 | 7/11 | 7/11 | 6/11 | 7/11 |
| copy last position | 1/11 | 2/11 | 1/11 | 2/11 | 2/11 |

Our model with 10 moves: 11/11 = 100.0% [74.1, 100.0].

Trained on 10 random picks of the moves instead (average, and in brackets the worst and the best pick):

| learner | 1 move | 2 moves | 3 moves | 5 moves | 10 moves |
| --- | --- | --- | --- | --- | --- |
| our model | 95% (82 to 100) | 100% (100 to 100) | 100% (100 to 100) | 100% (100 to 100) | 100% (100 to 100) |
| neural network | 48% (27 to 64) | 46% (36 to 64) | 55% (18 to 64) | 64% (64 to 64) | 64% (64 to 64) |
| copy last position | 13% (0 to 27) | 14% (0 to 18) | 15% (0 to 27) | 13% (0 to 27) | 17% (9 to 27) |
<!-- owner:end -->

The bracket after the percentage is a 95% Wilson interval. This is one person showing one
arrangement on one day, and the features were written with a line in mind. It is a good sign,
not proof for every person or shape.

## Try it without a webcam

These are for testing the parts, and for the experiments below. A pretend person acts out a
goal and answers the questions; the arm then does it on a table it has not seen:

```bash
taskmaster teach --simulate behind --demos 1 --seed 5
taskmaster run
```

Add `--interactive` to answer the questions yourself, and `--viewer` to watch the arm.

Two example pictures (drawings) work too. Several goals fit them, so it will ask you:

```bash
taskmaster teach --images examples/before.jpg examples/after.jpg
taskmaster run --images examples/table.jpg
```

If you answer "that exact spot", the arm reports `blocked`: on the new table another block
is in the way there. That is the intended behaviour.

`taskmaster teach --camera 0 --demos 2` learns from several demonstrations, taking each
picture when you press SPACE. It needs the printed markers and coloured cubes.

**Whose left?** Always the **robot's** left. On paper it stands on the camera's side, so its
left is the left of the picture. With printed markers it stands between markers 0 and 1. The
window shows an arrow.

## Reproduce the results

```bash
taskmaster eval report
```

rebuilds every table and chart, and the results section above, from the logs. To run
the experiments again as well (about 14 minutes on a 2-core laptop, 4 of them for `learning`;
the same seeds give the same runs):

```bash
taskmaster eval all
```

`taskmaster eval relations`, `acting`, `camera`, `methods`, `learning` or `owner` runs just one
(`owner` uses the real moves in `results/arrangements/`). Add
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
| [watch.py](src/taskmaster/watch.py) | watches live, and notices when you have moved something |
| [paper.py](src/taskmaster/paper.py) | finds the sheet of paper, and from it the camera |
| [things.py](src/taskmaster/things.py) | learns what your three things look like, and tells them apart |
| [arm_window.py](src/taskmaster/arm_window.py) | shows the arm next to the live camera picture |
| [act.py](src/taskmaster/act.py) | goal to a free, reachable spot, to a checked plan, to the arm |
| [show.py](src/taskmaster/show.py) | records your moves of a new arrangement |
| [arrange.py](src/taskmaster/arrange.py) | the learned model: features, training, scores |
| [shapes.py](src/taskmaster/shapes.py) | the simulated teacher and the learners it is compared with |
| [evaluate.py](src/taskmaster/evaluate.py) | the simulated person, the experiments, the tables |
| [synthetic.py](src/taskmaster/synthetic.py) | draws the pretend pictures used for testing |

The seven goals below use no machine learning, and nothing here uses a language model. Only new
arrangements are learned, by `arrange.py`. The central idea of `infer.py`: the
fewer places a goal would have allowed, the more convincing it is that the block landed
in one of them. A learned arrangement competes with the seven on the same terms: its model says
how much more probable the landing was than a blind guess. The central idea of `ask.py`: the best question is the one whose answer
is hardest to predict.

Goals: left of, right of, behind, in front of, near, in the bowl, at a position.

## Limitations

- **The people in the comparison of methods are simulated.** They answer every question
  truthfully, never say "I don't know", and place blocks evenly at random wherever their goal
  allows, which is exactly what the inference assumes. Real people are untidier, so expect
  worse results. It also means "always ask" is close to perfect by design.
- **The real camera was tried, not measured.** The owner tested `taskmaster watch` with a real
  webcam and real hands, and reports that it worked. That is one person, and how exactly the
  camera saw the table was not measured. The camera errors in millimetres above come from
  drawings, which have no reflections, patterned tables, hands or strong lens distortion.
- **It copies results, not movements.** It learns where blocks end up, not how your hand
  moved. A hand held perfectly still over the table can look like a finished move.
- **In the simulator every thing is a 4 cm cube,** painted in your thing's colour. The bowl
  goal is only available with `--cubes`.
- **The arm is simulated.** Nothing here has moved a real robot.
- **It copies between moves, not during them.** It waits until your hand is gone, and one move
  takes the arm about 20 seconds. What you do meanwhile is copied afterwards.
- **One goal at a time**, from a list of seven kinds, about one block. "Red left of blue
  AND green in the bowl" cannot be learned.
- **It can be confident and wrong.** If one goal fits a demonstration far better than the
  rest, it does not ask, even when the person meant something else.
- **Learned arrangements are young.** The model can only learn what its features describe and
  never tells the other two things apart. With real moves it has been tested on one person and one
  arrangement. When there is little room, the best spot left may be a poor one.
- **Small world:** three things that look different, on a 28 x 64 cm area. Which way a thing
  is turned is not detected.
- The arm does not move other blocks out of the way. It reports `blocked` instead.

## Development

```bash
pytest -n 3
ruff check . && ruff format --check .
```

[PROGRESS.md](PROGRESS.md) is the diary: what each phase built, its real output, decisions
and known problems. [CLAUDE.md](CLAUDE.md) holds the working rules.

## Contributing

Reports from real webcams are especially welcome, also when it simply worked. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache License 2.0](LICENSE). lang2act has the same license. The model of the Franka Panda
arm is not part of this repository: `fetch_panda.sh` downloads it from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), and it carries its
own license.
