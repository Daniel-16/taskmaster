# Results

Written by `taskmaster eval report` from the logs in this folder.

## Phase 0: lang2act's relations, unchanged

From `relations/runs.jsonl`.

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

## Phase 3: one demonstration, questions, then the arm

From `acting/runs.jsonl`.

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

## Phase 4: positions from drawn pictures

From `camera/runs.jsonl`.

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

## Phase 5: when should a robot ask?

From `methods/runs.jsonl`.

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

![Goal accuracy, task success and questions by method](methods.png)
