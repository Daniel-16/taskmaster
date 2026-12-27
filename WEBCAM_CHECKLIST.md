# Webcam checklist

**Status: TRIED BY THE OWNER, NOT MEASURED.** The owner tested `taskmaster watch` with a real
webcam and real hands, and reported on 2026-12-24 that it worked. No lesson was logged, and
the ruler table in step 5 has not been filled in. Lessons are saved from now on. Allow about
15 minutes.

## You need
- **One blank sheet of A4 paper**, and some tape. (Not US Letter: the sizes differ.)
- A table that is coloured, or darker than the paper. Put other paper away.
- **Three small things**, 2 to 5 cm wide, each with its own colour. Bottle caps are ideal.
  Nothing white (it vanishes on the paper), grey (looks like a shadow), glass or shiny metal.
- A webcam (a laptop's own will do) and a ruler.

## 1. Lay the paper
- [ ] Lay the sheet **on its side**: a long edge towards the laptop. Tape it down.
- [ ] Tilt the screen until the camera sees the paper's **far edge, and its left and right
      side, with some table next to them**. The edge nearest the laptop may be out of view.
      Do not move the laptop afterwards.
- [ ] The imaginary robot stands where the laptop is, so its left is the left of the picture.
      **If you sit opposite the laptop, that is your right.**

## 2. Check what it sees
- [ ] `taskmaster watch` opens a window. A thin yellow line follows the edge of the paper, and
      the yellow arrow "robot's left" points left.
- [ ] If it says it cannot find the paper: are the far edge, the left and the right side in
      view? Is other paper touching it? Is a hand or sleeve over an edge?
- [ ] If the yellow line goes round something else, or only part of the paper, do not go on:
      change the light or move the paper first.
- [ ] Hold up some writing. If it is mirrored in the window, turn off mirroring in your
      webcam's settings, or left and right will be swapped.

## 3. Show it your things
- [ ] Put all three on the paper, not touching, and take your hands away. A white line should
      go round each. After about a second each gets a colour name. Are the names sensible?
- [ ] If it says it sees more or fewer than three, look at the white lines: is something else
      on the paper, or is one too pale or too close to the bottom of the picture?
- [ ] Keep them at least 7 cm apart, middle to middle. The arm needs room for its fingers and
      says `blocked` otherwise.
- [ ] Lean over so that your shadow falls on them. Are they still found, with the same names?

## 4. Let it watch you
- [ ] When it knows your things, a second window opens with the arm. Do its blocks lie like yours?
- [ ] Move one thing and take your hand away. Does it notice within about two seconds, and
      name the right one? It should do nothing while your hand is still there.
- [ ] The arm moves the same block. **The others must stay where they are.**
- [ ] Move another thing, without pressing anything. The arm must go on from where it was, and
      not lay its blocks out again. Repeat this five times.
- [ ] Answer a question with a key in the camera window, mix the things up, and press g. The arm
      should do what you meant. Does every label stay with the right thing?
- [ ] Move something again. The arm should go back to copying your table.
- [ ] If it never notices: is something flickering or moving on the paper? If it notices
      too early: move without pausing for more than a second.
- [ ] Press q. If you answered questions, the terminal says how many lessons were saved in
      `results/real_people/runs.jsonl`. `taskmaster eval report` puts them in the README.

## 5. Measure the error with a ruler
The window shows each thing's position in the ARM'S metres, which are 4/3 of yours. Put the
**middle** of one thing at each point below and write down what the window says.
Error in mm = 1000 x sqrt((x_seen - x)^2 + (y_seen - y)^2).

If the near edge of the paper is out of view, the program must guess your camera's zoom, so
x can be 1 to 2 cm off. Left and right (y) are hardly affected.

| Window should say (x, y) | From the paper's edge near the laptop | From its left or right edge | Seen x | Seen y | Error (mm) |
| --- | --- | --- | --- | --- | --- |
| 0.40, +0.12 | 4.5 cm | 5.9 cm from the left | | | |
| 0.40, -0.12 | 4.5 cm | 5.9 cm from the right | | | |
| 0.48, 0.00 | 10.5 cm | 14.9 cm (the middle) | | | |
| 0.56, +0.12 | 16.5 cm | 5.9 cm from the left | | | |
| 0.56, -0.12 | 16.5 cm | 5.9 cm from the right | | | |

- [ ] **Under 10 mm everywhere:** as good as the drawn pictures.
- [ ] **10 to 20 mm:** usable, but near the limit; the goal inference allows about 20 mm.
      Look down more steeply.
- [ ] **Over 20 mm:** do not trust the results. Usual causes: a yellow line that does not
      follow the paper, paper that is not A4, or a wide-angle lens that bends straight lines.

## 6. Teach it a new arrangement
- [ ] `taskmaster show line`, with the same setup. If you can, keep ALL of the paper in view:
      positions are more exact then.
- [ ] Start with the things NOT in a line. Put ONE of them in a line with the others and take
      your hand away. It should say "Saved move" and name the thing you moved.
- [ ] Now mix them, so that they are not in a line any more, and wait for "New table". Then make
      the next line. Never make the line while mixing: the move after it is what gets saved.
- [ ] Repeat, ten times. Vary the direction and the distances, and whether the thing goes between
      the others or at the end. If you see no line after "Saved move", press u.
- [ ] `taskmaster learn`. For a line, "on the line" should be among the features that matter most.

## 7. Let the robot make the arrangement (the test of ML4)
- [ ] `taskmaster watch`. The terminal should say "You taught me: line".
- [ ] Put one thing in a line with the others. After the copy, choose "making a line with the
      others" if it asks. Otherwise press y.
- [ ] Mix the things so that they are NOT in a line, at least 8 cm apart, and wait until the
      robot has copied that. Moving two at once is quicker than one by one.
- [ ] Press g. Does the robot make a line? Answer y or n.
- [ ] Repeat the last two steps until you have done 10 tables. At least 9 must be right.
- [ ] Press q, then `taskmaster eval report`. The README then shows how many were right, measured on
      the robot's own table.

## If you have a printer
`taskmaster markers` makes a PDF with four markers and a "bowl" disc, to print at 100%. Tape
the markers down 80 x 44 cm apart, as the PDF says; both diagonals must be 91.3 cm. Then use
`taskmaster watch --markers`. With red, green and blue 4 cm cubes, `taskmaster watch --cubes`
needs no showing and adds the goal "in the bowl". The other camera commands
(`teach --camera`, `run --camera`) also need the markers and cubes. With markers the robot
stands at the edge between markers 0 and 1, wherever the camera is.
