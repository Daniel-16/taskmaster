# Progress

A new session should read this file, then continue from the first phase below
that is not marked PASSED.

| Phase | Status |
| --- | --- |
| 0 Setup | PASSED |
| 1 Inference | not started |
| 2 Asking | not started |
| 3 Acting | not started |
| 4 Webcam | not started |
| 5 Evaluation | not started |
| Final check | not started |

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

## Ideas (not built, outside the phases)

- Learn goals about several blocks at once ("red left of blue AND green in bowl").
- "Near the bowl", "between two blocks", "in a line".
- Move a blocking block out of the way instead of reporting it.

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
