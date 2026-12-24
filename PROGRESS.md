# Progress

A new session should read this file, then continue from the first phase below
that is not marked PASSED.

| Phase | Status |
| --- | --- |
| 0 Setup | PASSED |
| 1 Inference | PASSED |
| 2 Asking | PASSED |
| 3 Acting | PASSED |
| 4 Webcam | PASSED on drawn pictures. With a real camera, see Live watching |
| 5 Evaluation | PASSED |
| Final check | PASSED |
| Live watching | Works on a drawn desk. The owner tested it with a real webcam and real hands and reports that it works; not measured |
| Real people | Every lesson is saved. No finished ones yet, see the end |

**Hardware:** Intel i7-6600U (2 cores, 4 threads), 14 GB memory, no GPU,
Ubuntu 26.04, Python 3.14.4. The disk was 98% full (9.4 GB free) at the start.

## Decisions (small choices, simplest option taken)

- lang2act is pinned at commit `270b652`. Its nested model library is huge, so
  `scripts/fetch_panda.sh` downloads only the Panda folder at the commit it pins.
- A layout is a plain dictionary, name -> (x, y) in metres, in the robot's frame.
- "Left of" means a quarter-turn wedge on the robot's left: at least 4 cm that way
  and further that way than sideways. So left/right/behind/in front never overlap.
- "Near" means block centres at most 12 cm apart. "At a position" means within
  3 cm. "In the bowl" uses lang2act's own 9 cm bowl radius.
- The bowl is used only for `in_bowl`, never as the reference for "left of".
- A goal must be true after AND not clearly true before, or it does not explain why
  the person moved anything.
- "Red left of blue" and "blue right of red" count as one goal.
- Boundaries are 2 cm forgiving during inference (three times the error expected
  when each coordinate is off by about 5 mm).
- One goal at a time. If two blocks move, the system says so and still looks for a
  single goal.
- The simulated person puts the block anywhere that satisfies the goal, chosen
  evenly at random, except that they never drop it in the bowl by accident. Exact-spot
  goals are never on the patch of table where the bowl can be.
- A goal is "plausible" if it is at least a tenth as likely as the best one.
- A question names at most two things. After two "I don't know"s it stops asking and
  requests another demonstration. After "neither", a lone leftover must be confirmed.
- The arm drops a block at the free spot closest to the natural one (12 cm to the
  side, or 10 cm for "near"), keeping 8 cm between block centres for its fingers.
- Test tables are random, but never ones where the goal is already true or where no
  free spot could satisfy it. Those cases have their own tests.
- One extra module, `synthetic.py`, draws the pretend webcam pictures.
- Only marker CENTRES are used, so they can be taped down at any rotation.
- For the camera, the "bowl" is a flat printed magenta disc. Magenta, because wooden
  tables and skin look too much like yellow or orange.
- Real blocks are assumed to be 4 cm cubes, one each of red, green and blue.
- The four methods and the 10% plausibility limit were fixed before the full Phase 5 run
  and not changed after seeing its results.

## Ideas (not built, outside the phases)

- Learn goals about several blocks at once ("red left of blue AND green in bowl").
- "Near the bowl", "between two blocks", "in a line".
- Move a blocking block out of the way instead of reporting it.
- Turn the gripper when a neighbour or the bowl's rim is in the way.
- A less tidy simulated person: wrong answers, "I don't know", favourite distances.
- Detect how a block is turned.

---

## Phase 0: setup

**Plan.** Make the project skeleton, install lang2act unchanged, and measure how
reliably its arm does the four relations. This is the baseline everything else
stands on: if the arm cannot do them, no amount of clever inference will help.

**What was built.** The simulator is a physics engine (MuJoCo) with a model of a
real robot arm in it. For each of 80 runs we make a random table, tell the arm
"put this block left of that one", and then check the *table*, not only the arm's
own report. `goals.py` holds the definition of each goal; `act.py` sets up
tables and runs plans; `evaluate.py` logs every run.

**Command:** `taskmaster eval relations`

**Output:**

```
| relation | success | rate [95% Wilson interval] |
| --- | --- | --- |
| left_of | 16/20 | 80.0% [58.4, 91.9] |
| right_of | 20/20 | 100.0% [83.9, 100.0] |
| behind | 19/20 | 95.0% [76.4, 99.1] |
| in_front_of | 20/20 | 100.0% [83.9, 100.0] |
| all | 75/80 | 93.8% [86.2, 97.3] |

Failures:
- seed 9, blue left of red: place: object_dropped (drop spot was 11.8 cm from the centre of the bowl)
- seed 10, blue left of green: place: object_dropped (drop spot was 8.4 cm from the centre of the bowl)
- seed 14, blue left of red: place: object_dropped (drop spot was 8.9 cm from the centre of the bowl)
- seed 15, red left of blue: place: motion_error (drop spot was 10.0 cm from the centre of the bowl)
- seed 1, red behind green: place: object_dropped (drop spot was 0.8 cm from the centre of the blue)
```

**Why the failures happened.** lang2act always drops the block exactly 12 cm from
the reference and never checks that spot is free. All four `left_of` failures
aimed at the bowl's rim (rim is about 9 cm from its centre), and the `behind`
failure aimed at a spot already taken by the third block. None was a reach
problem. Phase 3 fixes this by choosing a free spot.

**Known problems.** Some "successes" also landed very close to another block and
probably nudged it. The goal was still true, so they count.

**Questions you should be able to answer**
1. Why do we check the final table as well as whether every step succeeded?
2. Why must lang2act be installed with `-e` (editable)?
3. Why does `left_of` fail more often than `right_of`? (Hint: where is the bowl?)

---

## Phase 1: inference, no camera

**Plan.** Represent a demonstration as two layouts. List every possible goal, rule
out those that do not fit, rank the rest. Prove it on hand-written and random tables.

**What was built.** `infer.py` works like a detective:
1. List every goal that could be about the block that moved.
2. Rule out any goal that is not true afterwards, or was already true before.
3. Rank what is left. The fewer places a goal allows, the more convincing it is
   that the block landed in one of them. The bowl covers a small part of the table,
   so landing in it is strong evidence for "in the bowl".

**Command:** `taskmaster teach --simulate near --demos 1 --seed 2`

**Output:** (Phase 2 later added the question that follows this list.)

```
Positions are metres in the robot's frame; +y is the ROBOT'S left.

Demonstration 1
  bowl        (0.46, +0.26) -> (0.46, +0.26)
  red_cube    (0.37, +0.06) -> (0.37, +0.06)
  green_cube  (0.54, -0.20) -> (0.54, -0.20)
  blue_cube   (0.36, -0.14) -> (0.38, -0.04)  <- moved

Goals that fit, most likely first:
   73.4%  blue close to red
   16.5%  blue left of green
   10.1%  blue at the spot (0.38, -0.04)

(The simulated person secretly wanted: blue close to red)
```

The same person after a second demonstration (`--demos 2`):

```
Positions are metres in the robot's frame; +y is the ROBOT'S left.

Demonstration 1
  bowl        (0.46, +0.26) -> (0.46, +0.26)
  red_cube    (0.37, +0.06) -> (0.37, +0.06)
  green_cube  (0.54, -0.20) -> (0.54, -0.20)
  blue_cube   (0.36, -0.14) -> (0.38, -0.04)  <- moved
Demonstration 2
  bowl        (0.43, +0.20) -> (0.43, +0.20)
  red_cube    (0.59, +0.12) -> (0.59, +0.12)
  green_cube  (0.45, +0.01) -> (0.45, +0.01)
  blue_cube   (0.40, -0.26) -> (0.61, +0.06)  <- moved

Goals that fit, most likely first:
  100.0%  blue close to red

(The simulated person secretly wanted: blue close to red)
```

**Bugs found on the way.**
- The forgiveness at boundaries was too small for the noise and lost the true goal
  once in 60 tries.
- "At this spot" was given too much credit, so MORE demonstrations made `in_bowl`
  worse. The gate tests missed it; a wider check on random tables did not. It is now
  a regression test.
- The simulated person could search forever for a table that suited their goal.

**Known problems.** One demonstration is rarely enough: usually 3 or 4 goals fit.
That is a fact about demonstrations, not a bug, and it is why Phase 2 exists.

**Questions you should be able to answer**
1. Why does "in the bowl" beat "left of blue" when a block lands in the bowl and
   both are true?
2. Why does "at this exact spot" always fit a single demonstration?
3. Why must a goal be false BEFORE the move to count as an explanation?

---

## Phase 2: asking

**Plan.** If more than one goal is plausible, ask. Choose the question that teaches
the most. Release a goal only when it is clear or confirmed.

**What was built.** `ask.py` holds a conversation. Think of "20 questions": a good
question is one whose answer you cannot predict. It scores every possible question by
how unpredictable the answer is and asks the best. There are three kinds: "this goal
or that goal?", "does it matter where red is compared to blue, or to green?", and a
plain "did you want this?". The conversation always ends in one of two states: `clear`
(with a goal) or `stuck` (no goal, nothing moves, show me again).

**Command:** `taskmaster teach --simulate behind --demos 1 --seed 5`
(add `--interactive` to answer the questions yourself)

**Output:**

```
Positions are metres in the robot's frame; +y is the ROBOT'S left.

Demonstration 1
  bowl        (0.48, +0.22) -> (0.48, +0.22)
  red_cube    (0.57, -0.17) -> (0.57, -0.17)
  green_cube  (0.39, +0.01) -> (0.53, -0.20)  <- moved
  blue_cube   (0.37, -0.30) -> (0.37, -0.30)

Goals that fit, most likely first:
   38.1%  green right of red
   23.4%  green close to red
   20.8%  green behind blue
   13.2%  green in front of red
    4.5%  green at the spot (0.53, -0.20)

Did you want green right of red, or just close to it?
> neither   (simulated answer)

Did you want green behind blue, or in front of red?
> green behind blue   (simulated answer)

Goal after 2 question(s): green behind blue

(The simulated person secretly wanted: green behind blue)
```

**Known problems.** With a single demonstration it can be confident and wrong, so it
does not ask when it should. Phase 5 measures how often. The simulated person always
answers truthfully and never says "I don't know"; a real one will not be so tidy.

**Questions you should be able to answer**
1. Why is a question with a predictable answer a waste of the person's time?
2. What is the difference between answering "neither" and "I don't know"?
3. Why does a leftover goal have to be confirmed after a "neither"?

---

## Phase 3: acting

**Plan.** Pick a free, reachable spot that satisfies the goal, hand lang2act a
validated plan, then check the table. Return a named reason for everything that
cannot be done.

**What was built.** `act.py` turns a goal into a place to put the block.
- `TaskSkills` extends lang2act's `Skills` so `place` can aim at any position. To
  lang2act's validator the chosen spot looks like one more named place.
- "Can I reach it?" is answered by inverse kinematics: working backwards from where
  the hand must be to the seven joint angles that put it there. No solution means
  out of reach.
- Everything else gets a clear answer instead of a crash: `already_done`, `blocked`,
  `out_of_reach`, `missing`, `not_clear`, `arm_failed`.

**Commands:** `taskmaster eval acting`, or by hand: `taskmaster teach ...` and then
`taskmaster run` (add `--viewer` to watch the arm).

**Output of `taskmaster eval acting`** (one demonstration each, 5 mm of noise):

```
| goal type | success | rate [95% Wilson interval] | right goal | right goal, arm failed | questions per run |
| --- | --- | --- | --- | --- | --- |
| left_of | 20/20 | 100.0% [83.9, 100.0] | 20/20 | 0 | 1.40 |
| right_of | 20/20 | 100.0% [83.9, 100.0] | 20/20 | 0 | 1.25 |
| behind | 20/20 | 100.0% [83.9, 100.0] | 20/20 | 0 | 1.10 |
| in_front_of | 20/20 | 100.0% [83.9, 100.0] | 20/20 | 0 | 0.80 |
| near | 19/20 | 95.0% [76.4, 99.1] | 19/20 | 0 | 0.95 |
| in_bowl | 20/20 | 100.0% [83.9, 100.0] | 20/20 | 0 | 1.05 |
| at_position | 19/20 | 95.0% [76.4, 99.1] | 20/20 | 1 | 1.65 |
| all | 138/140 | 98.6% [94.9, 99.6] | 139/140 | 1 | 1.17 |

Failures:
- near seed 7: wanted green close to red, chose green behind red, done 
- at_position seed 8: wanted red at the spot (0.57, 0.02), chose red at the spot (0.57, 0.01), blocked There is no free space to put red at the spot (0.57, 0.01).
```

**Output of `taskmaster run`:**

```
Goal: blue left of green
Table before and after
  red_cube    (0.42, -0.05) -> (0.42, -0.05)
  green_cube  (0.35, -0.24) -> (0.35, -0.24)
  blue_cube   (0.53, -0.07) -> (0.35, -0.12)  <- moved
  bowl        (0.52, +0.23) -> (0.52, +0.23)
Result: done.
```

No goal type is below 80%. The `near` miss was a confident wrong guess: "behind" fitted
the single demonstration much better, so it never asked. The `at_position` miss was
refused as blocked: the learned spot was 1 cm off, just enough to be too close to a
neighbouring block.

**Known problems.** The arm assumes blocks are lined up with the table; it does not
plan around obstacles, it simply carries blocks above them.

**Questions you should be able to answer**
1. What is inverse kinematics, and how does it tell us something is out of reach?
2. Why does "at this exact position" get blocked more easily than "left of"?
3. Why does the arm act on what it SAW rather than on the simulator's true positions?

---

## Phase 4: webcam

**Plan.** Find four printed markers, work out where the camera is, find blocks by
colour, and trace their pixels back to the table. Test on drawings with known answers.

**What was built.** `observe.py` turns a picture into positions:
1. Four ArUco markers (square barcodes) tell it which pixel is which table point.
2. From those it works out the camera's position and zoom.
3. It corrects the room's tint by making the markers' paper white, then finds each
   colour.
4. A block is 4 cm tall, so its middle floats above the table. It follows the camera's
   line of sight only down to 2 cm height, or every block would seem further away.

`synthetic.py` draws the test pictures: slanted views from any side, dim, warm, cool and
uneven light, shadows, blur, noise, lens bend and markers taped 1 mm off.

**Left always means the ROBOT'S left.** Every picture says where that is, for example
"Left = the ROBOT'S left, which is the RIGHT of this picture".

**Commands:** `taskmaster markers`, `taskmaster teach --camera 0`,
`taskmaster run --camera 0`, and without a webcam:
`taskmaster teach --images examples/before.jpg examples/after.jpg`,
`taskmaster eval camera`.

**Output of `taskmaster eval camera`:**

```
Phase 4: positions from drawn pictures

| condition | things found | median error (mm) | 95% within (mm) | worst (mm) |
| --- | --- | --- | --- | --- |
| camera 35 degrees up | 200/200 | 1.5 | 6.0 | 7.2 |
| camera 50 degrees up | 200/200 | 1.4 | 4.7 | 5.8 |
| camera 70 degrees up | 200/200 | 1.6 | 3.5 | 4.2 |
| camera 88 degrees up | 200/200 | 3.3 | 7.4 | 10.4 |
| normal light | 160/160 | 1.4 | 4.6 | 7.1 |
| dim light | 160/160 | 1.7 | 6.2 | 10.0 |
| warm light | 160/160 | 1.7 | 5.7 | 7.4 |
| cool light | 160/160 | 2.0 | 6.7 | 10.4 |
| uneven light | 160/160 | 1.6 | 5.7 | 8.2 |
| all pictures | 800/800 | 1.7 | 6.1 | 10.4 |

From pictures alone to a moved block:

| goal type | success | rate [95% Wilson interval] | right goal | questions |
| --- | --- | --- | --- | --- |
| left_of | 10/10 | 100.0% [72.2, 100.0] | 10/10 | 1.40 |
| right_of | 10/10 | 100.0% [72.2, 100.0] | 10/10 | 1.20 |
| behind | 10/10 | 100.0% [72.2, 100.0] | 10/10 | 1.20 |
| in_front_of | 10/10 | 100.0% [72.2, 100.0] | 10/10 | 0.90 |
| near | 10/10 | 100.0% [72.2, 100.0] | 10/10 | 1.30 |
| in_bowl | 10/10 | 100.0% [72.2, 100.0] | 10/10 | 1.00 |
| at_position | 10/10 | 100.0% [72.2, 100.0] | 10/10 | 1.50 |
| all | 70/70 | 100.0% [94.8, 100.0] | 70/70 | 1.21 |
```

**Bugs found on the way.** The first version lost whole pictures. First cause: blocks
hid markers that were taped too close, so the markers moved 4 cm outwards. Second cause:
far markers were too small to read, so the picture is now enlarged before searching.
Also, markers in the right order but started from the wrong corner are now refused.

**Known problems.**
- The errors in millimetres were measured on drawings, which do not have reflections,
  patterned tables, hands, or strong lens distortion. On a real camera they have not been
  measured (step 5 of WEBCAM_CHECKLIST.md).
- One marker taped a few centimetres off is usually not noticed.
- From straight above, the error roughly doubles (about 3 mm in the middle case),
  because a close wide camera and a far zoomed one take the same picture.
- How a block is turned is not measured; the simulated blocks are always square on.

**Questions you should be able to answer**
1. Why do we need four markers and not two?
2. Why would every block seem too far away if we ignored that blocks have height?
3. Why does good accuracy on drawings not prove it works on your desk?

---

## Phase 5: evaluation

**Plan.** Give a simulated person a hidden goal. Try four ways of learning it with 1 to 5
demonstrations, on a table nobody has seen. Log everything; build tables only from logs.

**What was built.**
- `SimulatedUser` keeps the goal private. The learner is only handed demonstrations and
  plain answers ("0", "1", "neither").
- Every method gets the same demonstrations and the same test table, so a difference
  comes from the method and not from luck.
- A wrong goal is counted apart from an arm failure, and a wrong goal that satisfied the
  person by chance is counted as "lucky", not as understanding.
- `taskmaster eval report` rebuilds REPORT.md, the chart and the README's results
  section from the logs without running anything.

**How we know the hidden goal cannot leak.** A test gives a SEPARATE program only the
demonstrations and the answers, in which the simulated person does not even exist. It
must reach exactly the same decisions, and it does. A second test follows every reference
a learner holds and checks none leads to the person; a third leaks on purpose to
prove that check can fail.

**Commands:** `taskmaster eval methods` (several minutes), `taskmaster eval report`

**Output of `taskmaster eval methods`:**

```
Phase 5: when should a robot ask?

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
```

**In plain words.**
- One demonstration plus one or two questions is worth about four demonstrations.
- Asking only when unsure is not better at understanding than always asking. It saves
  questions: nearly none are needed after three demonstrations.
- Guessing without asking is fine from about three demonstrations on.
- Copying the position is only right when the person really meant that exact spot.

**Known problems.**
- The simulated person is honest, consistent, and places blocks evenly at random, which
  is exactly what the inference assumes. Real people will do worse. This also makes
  "always ask" nearly perfect by design.
- Our method was confident and wrong 4 times in 700. Each time it asked nothing.
- The arm failed on 2 of 140 tables. On one, the block stood 15 cm from the bowl and an
  open gripper finger hit the rim on the way down (`motion_error`). On the other,
  only the copying method failed: its spot was slightly off, so a block just outside the
  real spot looked "already done". Turning the gripper would fix the first.

**Questions you should be able to answer**
1. Why must all four methods see the same demonstrations and the same table?
2. "Best guess" understood 58% of simulated people but succeeded in 61% with one demonstration. How can it
   succeed more often than it understands?
3. What does the bracket in "58% [50, 66]" mean, and why would fewer people widen it?

---

## Final check

**Plan.** Clone the repository into an empty folder, make a new virtual environment and
follow the README literally, using plain `pip`.

**What happened.** Installing took about a minute and a half. Every documented command
that does not need a webcam was run. It found three things, all fixed:
- `taskmaster run --viewer` did the task but then hung or crashed on exit. The window
  draws on its own thread, and Python shut the graphics library down underneath it. We
  now wait for that thread.
- The example pictures were older than the drawing code; they were redrawn.
- `markers.pdf` was not ignored by git.

`taskmaster eval all` in the fresh copy took 8 min 48 s and reproduced all four logs (630
records), REPORT.md and the chart byte for byte.

**Tests on the final code:** 131 passed in 196 s (127 in the fresh copy, before
`tests/test_cli.py` was added). After the viewer fix, `run --viewer` ended cleanly 3 times
out of 3; before it, it hung or crashed 4 times out of 4 that day.

**Worth knowing.** In the README's picture example, answering "that exact spot" ends in
`blocked`, because another block is in the way on the new table. The other answers tried
(in front of green, close to blue, left of green) end in `done`.

**Not checked at that time:** a real webcam (the owner has tried it since), a printed marker
sheet, Python 3.10, and the GitHub CI workflow, which runs only once this is pushed.

---

## Live watching (asked for by the owner after Phase 5)

**Why.** The owner pointed out that the project's main use must be a person in front of a
webcam, not a simulated person and typed commands. The simulated person stays, but only
for tests and the experiment.

**What was built.** `taskmaster watch`: the webcam stays on, notices when a block was moved
and the hand is gone, the arm copies the move, and then repeats what was meant each time
the blocks are mixed up. The only keys are answers to its questions, t and q.

**How it knows you are done.** Pictures are compared one after another. When nothing on the
table has changed for 1.2 seconds (2.5 while mixing), all blocks are visible and at least
one is somewhere else, that is a finished move.

**What went wrong on the way.**
- Comparing brightness missed a moving hand, as skin and wood are equally bright. It
  now compares colours.
- Two windows slowed the arm from 15 to 44 seconds. It now skips drawings when late: 16 s.
- Webcams were never asked for a large picture. They now are (1280 x 720).

**Tried with** real windows and a drawn video in place of the webcam: a drawn hand moved
red, the arm copied it, asked "left of blue, or just close to it?", and did it on a mixed
table (`done` both times).

**Known problems.** A hand kept perfectly still for over a second can look like a finished
move if every block is visible. It learns from one move at a time; press t to start again.

**Questions you should be able to answer**
1. Why does the program wait for the table to be still instead of looking at every picture?
2. Why does the arm first copy the exact spot, and only later do what you meant?
3. What happens if you move two blocks at once, and why?

---

## Any three everyday things (asked for by the owner)

**Why.** Nobody has red, green and blue 4 cm cubes lying around.

**What was built.** `taskmaster watch` first photographs the empty table, then asks for three
things, one at a time. Whatever differs from the empty table is the new thing. It
remembers the thing's colours and their proportions, works out its size, and names it by
its colour. The simulated cubes are painted to match. `--cubes` keeps the old way.

This is not model training. It is "spot the difference" plus comparing colour charts.

**Measured on drawings** (lemon, cap, striped matchbox, eraser, mug, tomato; two camera
angles; brightness from 0.7 to 1.2; not logged in results/, as it is not an experiment):
the same thing elsewhere on the table differed by at most 0.09 from how it was
remembered. Position error: about 2 mm in the middle, 3 mm at worst. The red-topped
matchbox and the tomato differ by as little as 0.07, so the program refuses that pair
(limit 0.25) and asks for something else.

**Tried with** the real program, real windows and a drawn video of a lemon, a cap and a
matchbox: named yellow, black and red, copied, one question, repeated on a mixed table.

**Known problems.** Grey things can pass for shadows. Glass and shiny things change their
looks. A thing with very different sides may be lost if it is turned over. Things that
touch, or hide each other, are seen as one. The bowl goal needs `--cubes`.

**Questions you should be able to answer**
1. Why does it need a photograph of the empty table?
2. How can it tell a shadow from a dark object?
3. Why refuse two similar things instead of guessing?

---

## Paper instead of printed markers (the owner has no printer)

**Replaced the same day:** it now uses ONE sheet, see the next section.

**What was built.** Three blank A4 sheets side by side measure 63 x 29.7 cm, almost exactly
the arm's work area. `taskmaster watch` finds that white rectangle once, while it is
empty, and uses its four corners as it used the markers. `--markers` keeps the old way.

**Decision.** Blank paper looks the same turned half round, so the robot stands on the
camera's side by agreement. Its left is then the left of the picture.

**Measured on drawings** (60 random camera positions 25 to 88 degrees up, dark to pale
tables, light from 0.6 to 1.1; not logged in results/, as it is not an experiment): paper
found 60 of 60 times. Position error 3.0 mm in the middle, 95% within 7.1 mm, worst
12.0 mm. The printed markers are a little more exact.

**What went wrong on the way.** One sheet could pass for three seen from the side. The long
side must now face the camera.

**Tried with** the real program, real windows and a drawn video of a lemon, a cap and a
matchbox on paper: it copied, asked one question and repeated it on a mixed table.

**Known problems.** White things vanish on the paper. A white or pale table hides the
paper's edge. US Letter paper would give wrong distances. If the paper shifts you must start
again. A mirrored webcam picture would swap left and right without a warning.

**Questions you should be able to answer**
1. Why are four corners enough to know where the camera is?
2. Why can the program not know by itself which side the robot is on?
3. Why does it look for the paper only once?

**First try with a real webcam (2026-12-24).** The webcam opened and sent pictures, then the
paper search crashed ("Singular matrix"): something in the room had two neighbouring edges in
one line, and the program tried to compute where they cross. It now rejects such shapes.
Drawn rooms had been too tidy to show this, so the tests now include messy ones.

---

## One sheet and three bottle caps (after the owner's first real photo)

**What the photo showed.** The laptop camera is so close that it only sees one sheet. The
near corners were out of view, the person's shadow covered half of the paper, and the
table is orange. Shadow: 49 to 62% of the light left. Paper in the shade is hardly brighter
than the lit table, but the table has little blue in it.

**What was changed.**
- One A4 sheet on its side, standing for the arm's area at 4/3 of its size. A 3 cm cap then
  is a 4 cm cube.
- Paper is found by its weakest colour channel instead of its brightness.
- Shadows may be darker, may wander, and may go away. Colours are compared as if each thing
  were well lit, judged by the paper around it.
- Colours are named by hue: the pale blue cap was "light blue", then "grey", now "blue".

**What went wrong on the way.** A shadow across the paper made its lit part look like a
smaller sheet, with positions 10 cm off. Taking the largest sheet instead was up to 2 cm off.
  Now each side is pulled onto the exact edge, and the outline with the sharpest edges wins, as
  shadows end softly and paper does not.

**Measured.** On the real photo: no shaded paper mistaken for a thing, red and green named
correctly (blue was being held). On 258 drawn desks with random laptop positions and
shadows: paper always found (258 of 258), worst corner error typically 1.1 mm, 2.4 mm at most. Not
logged in results/, as it is not an experiment.


**Known problems.** White and grey things do not work. A pale grey table looks like paper
in the shade.

---

## Three sides of the paper, and no more SPACE (after the owner's second real run)

**What happened.** The program sat at "Hold on, I am looking at the empty table" for ever.
The near corners of the paper were out of view, and the paper could not go further back as
it already reached the end of the table. And SPACE was accepted before the paper was found.

**What was changed.**
- The far, left and right side of the paper are enough. The two sides are parallel, but
  meet in the picture like rails; that point gives the camera's direction. The zoom cannot
  be measured this way: we assume a typical laptop's, lowered until the near edge falls out
  of view, as it does in the real picture.
- No photo of the empty table: on white paper, what is not white or shaded is a thing. All
  three are met at once. (With `--markers` a table can have any colour, so that way stays.)
- Shadows may have more tint (0.44 instead of 0.30). Second real photo: shadow up to 0.37,
  least colourful cap 0.53. The first photo alone had suggested 0.14.

**What went wrong on the way.**
- The end of the table, against dark clothes, is a clearer edge than paper on table, and was
  taken for the edge of the paper. Now paper must be on the inner side.
- Orange table just outside the paper counted as "not white". Now only the paper is searched,
  and a thing whose top sticks out over the far edge is placed by the part we can see.
- Two caps equally far away swapped their temporary numbers, which looked like movement.
- A strip of table at the bottom of the picture was a fourth "thing". Things cut off by the
  border of the picture are now ignored.

**A test that was replaced, not weakened.** "A sheet partly out of view is refused" was right
for the old way. It now says: refused if a side is hidden, found if only the near edge is.

**Measured.** Owner's real picture: paper found, caps named blue, red and green. The whole
program with real windows, fed with that picture and its caps cut out and moved: learned
"red left of blue" and did it on a mixed table. (Its first copy was `blocked`, rightly: red
stood 5 cm from blue.) 156 drawn desks with the laptop as close as the owner's: paper found
in 155, position error typically 5 mm, 95% under 18 mm, 25 mm at most, in arm-scale metres.
Not logged in results/, as it is not an experiment.

**With real hands.** The owner then tested the program with a real webcam and real hands, and
reported on 2026-12-24 that it all worked. It was one person, and nothing was logged, so there
are no numbers from it.

**Questions to be able to answer**
1. Why can three sides of a sheet show where the camera is, but not its zoom?
2. Why does the program no longer need a picture of the empty paper?
3. Why must an edge of the paper have paper on its inner side?

---

## Results with real people (asked for by the owner)

**Why.** All success rates so far are about simulated people, who always know what they want
and answer truthfully. Whether it understands real people has to be counted, not remembered.

**What was built.** `taskmaster watch` saves every lesson in `results/real_people/runs.jsonl`:
the person's number, the goal in mind, the goal learned, the questions asked and how the arm
did. The README has a section for it, outside the markers of the simulated results.

**Decisions.**
- The person writes down their goal BEFORE moving. Asked afterwards, they might just agree
  with whatever the robot said. The learning code never sees it; a test checks that a
  different goal in mind changes nothing about what is learned.
- "Something else" can be chosen, and then counts as not understood.
- Writing down the goal is optional and never holds anything up. Lessons without it are
  counted, but nobody can say whether the goal was right, and the README says so.
- No names and no pictures are saved. Lessons belong to person 1 unless `--person N` is given.
- The goal is right if it means the same thing ("blue right of red" is "red left of blue").
- The arm succeeded if it did the LEARNED goal on every mixed table where there was
  something to do. Without such a table it neither succeeded nor failed.
- Lessons stopped before a goal was settled are saved, left out of the averages, and
  mentioned in the README.
- The README numbers are filled in by `taskmaster eval report`, between their own markers, so
  nobody has to type a result. "58%" and "99%" now say "of simulated people".

**Command:** `taskmaster watch`, and afterwards `taskmaster eval report`.

**What went wrong on the way.** The first version, pushed on 2026-12-24, broke `watch`. It asked
for the goal with keys and waited for the answer, so when the owner simply moved something,
nothing happened and the simulator never opened. It had only been tried with keys being
pressed, never the way it was used the day before. Now a move always counts, and a test
plays a lesson in which no goal key, or only some, are pressed. Asking for the person's number
in the terminal would have held up the second session, so that became `--person`.

**Tried with** the real program, real windows and the real simulator window, with a drawn
webcam picture, in a scratch folder, WITHOUT pressing any goal key:

```
[  4.2s] I see blue, green, red.
[  8.8s] You moved red. The robot is copying you.
[ 12.1s] SIMULATOR WINDOW OPENED
[ 30.9s] The robot copied you.
Did you want red left of blue, or just close to it?
Learned: red left of blue
[ 37.7s] New table. The robot is doing: red left of blue.
[ 53.0s] The robot did it.
```

(The times and the line about the window were added by the script that ran it.)

**Known problems.**
- The owner tried the repaired version with a real webcam on 2026-12-24 and reports that it
  works. The log has three lessons from it: the arm copied the move each time (`done`), and each
  was stopped before a question was answered. So learning a goal from a real person, and
  repeating it on a mixed table, is not in the log yet.
- A wrong key in the menu gives a wrong record. Press t before moving anything to start again.
- Saying the goal first may make people place things more carefully than they would otherwise.

**Questions you should be able to answer**
1. Why must the goal be written down before the move, and not after the robot has guessed?
2. Why is one person doing 20 lessons weaker evidence than 20 people doing one each?
3. Why are stopped lessons mentioned instead of silently left out?
