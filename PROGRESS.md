# Progress

A new session should read this file, then continue from the first phase below
that is not marked PASSED.

| Phase | Status |
| --- | --- |
| 0 Setup | PASSED |
| 1 Inference | PASSED |
| 2 Asking | PASSED |
| 3 Acting | PASSED |
| 4 Webcam | PASSED on drawn pictures. NOT YET TESTED ON A REAL CAMERA |
| 5 Evaluation | PASSED |
| Final check | PASSED |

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
- NOT YET TESTED ON A REAL CAMERA. Do WEBCAM_CHECKLIST.md. The drawings do not have
  reflections, patterned tables, hands, or strong lens distortion.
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
2. "Best guess" understood 58% but succeeded in 61% with one demonstration. How can it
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

**Not checked:** a real webcam, a printed marker sheet, Python 3.10, and the GitHub CI
workflow, which runs only once this is pushed.
