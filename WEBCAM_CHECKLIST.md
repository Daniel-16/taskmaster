# Webcam checklist

**Status: NOT YET TESTED ON A REAL CAMERA.** Everything about the camera has only
been tested on drawn pictures. This list is how you find out whether it works for real.
Allow about 30 minutes.

## You need
- A webcam and a table at least 90 x 55 cm. Plain grey or white is best. If the table
  is strongly coloured, cover it with white paper.
- A red, a green and a blue cube, **4 cm wide**. Another size shifts the results, because
  the software assumes 4 cm when it corrects for height.
- A colour printer, scissors, tape, a ruler or tape measure.

## 1. Print
- [ ] `taskmaster markers` writes `markers.pdf` (2 pages). Print at **100%**, not "fit to
      page". The line on page 1 must measure 10 cm.
- [ ] Cut out the four markers along the dashed lines, **keeping the white border**, and
      the magenta disc. The disc is the "bowl".

## 2. Set up the table
- [ ] Decide where the imaginary robot stands: in the middle of one long side.
- [ ] Tape the markers down in a rectangle, measuring between marker **centres**:
      0 to 1 = 80 cm (the robot's side), 1 to 2 = 44 cm, 2 to 3 = 80 cm, 3 to 0 = 44 cm.
      Standing where the robot stands: 0 near left, 1 near right, 2 far right, 3 far left.
- [ ] Measure both diagonals. They must match (91.3 cm). **The software does not notice
      one marker being a few centimetres off**, so this step matters.
- [ ] Put the camera so it sees all four markers, looking down at 45 degrees or more.
      It must not move afterwards.

## 3. Check what it sees
- [ ] `taskmaster teach --camera 0 --demos 1` opens a window with live detections.
- [ ] All four markers have yellow outlines, and every block a white one.
- [ ] The yellow arrow says "robot's left". **If you sit opposite the robot, it points to
      your right.** That is correct. If it points the wrong way for where you decided the
      robot stands, the markers are half a turn round.
- [ ] Lights on and off, curtains open and closed: are the blocks still found?
- [ ] Cover a marker with your hand: a red message should name it.

## 4. Measure the error with a ruler
Positions on screen are in metres. x is the distance from the robot's edge plus 0.26 (so
the line between the centres of markers 0 and 1 is x = 0.26). y is the distance from the
middle line, positive towards the robot's left.

Put one block's **centre** at each point, using the ruler, and write down what the
overlay says. Error in mm = 1000 x sqrt((x_seen - x)^2 + (y_seen - y)^2).

| Place it at (x, y) | From the 0-1 line | From the middle line | Seen x | Seen y | Error (mm) |
| --- | --- | --- | --- | --- | --- |
| 0.36, +0.25 | 10 cm | 25 cm, robot's left | | | |
| 0.36, -0.25 | 10 cm | 25 cm, robot's right | | | |
| 0.48, 0.00 | 22 cm | 0 cm | | | |
| 0.60, +0.25 | 34 cm | 25 cm, robot's left | | | |
| 0.60, -0.25 | 34 cm | 25 cm, robot's right | | | |

- [ ] **Under 10 mm everywhere:** as good as the drawn pictures. 
- [ ] **10 to 20 mm:** usable, but near the limit; the goal inference allows about 20 mm.
      Look down more steeply and re-measure the markers.
- [ ] **Over 20 mm:** do not trust the results. Usual causes: a marker in the wrong place,
      blocks that are not 4 cm, or a wide-angle lens that bends straight lines.

## 5. Teach it something
- [ ] `taskmaster teach --camera 0 --demos 2`. Press SPACE for BEFORE, move ONE block, take
      your hand away, press SPACE for AFTER. Shuffle the blocks between demonstrations.
- [ ] Answer its question, if it has one. Did it learn what you meant?
- [ ] Shuffle again, then `taskmaster run --camera 0 --viewer`: the simulated arm copies
      your table and does the task.
