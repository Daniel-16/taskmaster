"""Draw the pretend webcam pictures in examples/, so the camera commands can be
tried without a webcam. These are drawings, not photographs."""

import cv2
import numpy as np

from taskmaster.synthetic import View, render

TABLES = {
    "before": {
        "red_cube": (0.40, -0.25),
        "green_cube": (0.56, -0.05),
        "blue_cube": (0.42, -0.06),
        "bowl": (0.50, 0.23),
    },
    "table": {
        "red_cube": (0.58, 0.05),
        "green_cube": (0.38, -0.02),
        "blue_cube": (0.48, -0.20),
        "bowl": (0.46, 0.25),
    },
}
TABLES["after"] = {**TABLES["before"], "red_cube": (0.43, 0.04)}  # red moves left of blue

for number, (name, layout) in enumerate(TABLES.items()):
    view = View(tilt=50, side=10, distance=1.25, zoom=0.9)
    picture = render(layout, view, "warm", np.random.default_rng(number))
    cv2.imwrite(f"examples/{name}.jpg", picture)
    print(f"examples/{name}.jpg")
