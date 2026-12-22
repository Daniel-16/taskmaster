"""Make pretend webcam pictures of a table whose true layout we know.

This is how the camera code is tested without a camera. The pictures copy what
makes real ones hard: a slanted view, tinted and uneven light, shadows, blur, lens
bend, markers taped down a little crooked, and blocks turned at any angle.

They are still drawings. Doing well here is necessary, not sufficient.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .goals import BLOCK_SIZE, BOWL, BOWL_RADIUS, Layout, Spot
from .observe import DICTIONARY, MARKER_SIZE, MARKERS, Camera

WIDTH, HEIGHT = 1280, 720
PAINT = {  # blue, green, red (OpenCV's order)
    "red_cube": (40, 35, 200),
    "green_cube": (60, 150, 45),
    "blue_cube": (190, 90, 35),
    BOWL: (150, 30, 200),
}
#: Name -> (brightness, warmth). Warmth > 0 is yellowish lamp light, < 0 is bluish.
LIGHTS = {
    "normal": (1.0, 0.0),
    "dim": (0.45, 0.0),
    "warm": (0.9, 0.22),
    "cool": (0.9, -0.18),
    "uneven": (0.95, 0.05),
}
_TABLE_SCALE = 1500  # pixels per metre of the flat table drawing
_TABLE_ORIGIN = (0.15, -0.50)  # its corner, in the robot's frame
_TABLE_SIZE = (1.00, 0.66)  # metres in y and x; beyond this the table is plain


@dataclass(frozen=True)
class View:
    """Where the pretend camera is."""

    tilt: float  # degrees above the horizon: 90 looks straight down
    side: float  # degrees around the table: 0 = opposite the robot, 180 = its side
    distance: float  # metres from the middle of the work area
    zoom: float  # like observe.Camera's: focal length / picture width

    def camera(self) -> Camera:
        tilt, side = np.radians([self.tilt, self.side])
        target = np.array([0.48, 0.0, 0.0])
        away = np.array([np.cos(tilt) * np.cos(side), np.cos(tilt) * np.sin(side), np.sin(tilt)])
        eye = target + self.distance * away
        up = np.array([-np.cos(side), -np.sin(side), 0.0])  # top of picture = far side
        right = np.cross(-away, up)
        right /= np.linalg.norm(right)
        rotation = np.array([right, np.cross(-away, right), -away])
        f = self.zoom * WIDTH
        matrix = np.array([[f, 0, WIDTH / 2], [0, f, HEIGHT / 2], [0, 0, 1]])
        return Camera(matrix, rotation, -rotation @ eye)


def random_view(rng: np.random.Generator, tilt: float) -> View:
    """A view from any side that has all four markers comfortably in the picture."""
    while True:
        view = View(tilt, rng.uniform(0, 360), rng.uniform(0.6, 1.6), rng.uniform(0.65, 1.15))
        corners = [
            (x + i, y + j, 0.0)
            for x, y in MARKERS.values()
            for i in (-0.05, 0.05)
            for j in (-0.05, 0.05)
        ]
        pixels = view.camera().to_pixels(corners)
        inside = (pixels > 15) & (pixels < np.array([WIDTH - 15, HEIGHT - 15]))
        # Close enough that the table fills a good part of the picture.
        if inside.all() and np.ptp(pixels[:, 0]) * np.ptp(pixels[:, 1]) > 0.3 * WIDTH * HEIGHT:
            return view


def render(
    layout: Layout,
    view: View,
    light: str,
    rng: np.random.Generator,
    hide_markers: tuple[int, ...] = (),
) -> np.ndarray:
    """Draw the table. Drawn at double size, then shrunk, for smooth edges."""
    camera = view.camera()
    double = np.diag([2.0, 2.0, 1.0])
    big = Camera(double @ camera.matrix, camera.rotation, camera.translation)
    size = (2 * WIDTH, 2 * HEIGHT)
    turns = {name: rng.uniform(-np.pi / 4, np.pi / 4) for name in layout}
    sun = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 1.0])

    table_colour = np.array([150, 170, 185]) + rng.uniform(-25, 25)
    flat = _flat_table(layout, turns, sun, rng, hide_markers, table_colour)
    # Flat drawing -> table metres -> picture pixels, in one matrix.
    metres = np.array(
        [
            [1 / _TABLE_SCALE, 0, _TABLE_ORIGIN[0]],
            [0, 1 / _TABLE_SCALE, _TABLE_ORIGIN[1]],
            [0, 0, 1],
        ]
    )
    onto_picture = big.matrix @ np.column_stack([big.rotation[:, :2], big.translation])
    image = cv2.warpPerspective(
        flat, onto_picture @ metres, size, flags=cv2.INTER_LINEAR, borderValue=table_colour.tolist()
    )

    eye = -camera.rotation.T @ camera.translation
    blocks = [name for name in layout if name != BOWL]
    for name in sorted(blocks, key=lambda n: -np.hypot(*(np.array(layout[n]) - eye[:2]))):
        _draw_block(image, big, eye, sun, layout[name], turns[name], PAINT[name])
    image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return _photograph(image, light, rng)


def _flat_table(
    layout: Layout,
    turns: dict[str, float],
    sun: np.ndarray,
    rng: np.random.Generator,
    hidden: tuple[int, ...],
    colour: np.ndarray,
) -> np.ndarray:
    """Everything that lies flat, seen from exactly above."""
    size = (int(_TABLE_SIZE[0] * _TABLE_SCALE), int(_TABLE_SIZE[1] * _TABLE_SCALE))
    table = np.full((*size, 3), colour, np.float32)

    def pixels(points: np.ndarray) -> np.ndarray:
        return ((points - np.array(_TABLE_ORIGIN)) * _TABLE_SCALE).round().astype(np.int32)

    if BOWL in layout:
        centre = pixels(np.array(layout[BOWL]))
        cv2.circle(table, centre.tolist(), int(BOWL_RADIUS * _TABLE_SCALE), PAINT[BOWL], -1)

    side = int(MARKER_SIZE * _TABLE_SCALE)
    for number, spot in MARKERS.items():
        if number in hidden:
            continue
        paper = np.full((side * 7 // 5, side * 7 // 5), 240, np.uint8)  # with a white border
        edge = (len(paper) - side) // 2
        pattern = cv2.aruco.generateImageMarker(DICTIONARY, number, side)
        # Flip it: our drawing has x down and y right, which mirrors the table.
        paper[edge : edge + side, edge : edge + side] = np.clip(pattern, 25, 240).T
        by_hand = np.array(spot) + rng.normal(0, 0.001, 2)  # taped down 1 mm off
        cx, cy = pixels(by_hand).tolist()
        half = len(paper) / 2
        turn = cv2.getRotationMatrix2D((half, half), rng.uniform(-8, 8), 1.0)
        turn[:, 2] += [cx - half, cy - half]
        where = cv2.warpAffine(np.ones_like(paper), turn, size[::-1])
        drawn = cv2.warpAffine(paper, turn, size[::-1])
        table[where > 0] = drawn[where > 0, None]

    shadow = np.ones(size, np.float32)
    for name in layout:
        if name != BOWL:
            foot = _square(layout[name], turns[name])
            both = np.vstack([foot, foot - sun[:2] * BLOCK_SIZE])
            cv2.fillConvexPoly(shadow, cv2.convexHull(pixels(both)), 0.65)
    return (table * cv2.GaussianBlur(shadow, (0, 0), 6)[..., None]).astype(np.uint8)


def _square(spot: tuple[float, float], turn: float) -> np.ndarray:
    h, c, s = BLOCK_SIZE / 2, np.cos(turn), np.sin(turn)
    corners = np.array([[h, h], [-h, h], [-h, -h], [h, -h]])
    return corners @ np.array([[c, s], [-s, c]]) + np.array(spot)


def _draw_block(
    image: np.ndarray,
    camera: Camera,
    eye: np.ndarray,
    sun: np.ndarray,
    spot: Spot,
    turn: float,
    paint: tuple[int, int, int],
) -> None:
    """Paint the faces of a cube that point towards the camera."""
    foot = _square(spot, turn)
    low = [(*p, 0.0) for p in foot]
    high = [(*p, BLOCK_SIZE) for p in foot]
    faces = [(high, np.array([0.0, 0.0, 1.0]))]
    for i in range(4):
        j = (i + 1) % 4
        outward = (foot[i] + foot[j]) / 2 - np.array(spot)
        faces.append(([low[i], low[j], high[j], high[i]], np.append(outward, 0) / (BLOCK_SIZE / 2)))
    for corners, outward in faces:
        if np.dot(eye - np.mean(corners, axis=0), outward) <= 0:
            continue  # this face looks away from us
        brightness = 0.55 + 0.45 * max(0.0, float(outward @ sun) / float(np.linalg.norm(sun)))
        colour = tuple(float(c) * brightness for c in paint)
        shape = camera.to_pixels(corners).round().astype(np.int32)
        cv2.fillConvexPoly(image, shape, colour)


def _photograph(image: np.ndarray, light: str, rng: np.random.Generator) -> np.ndarray:
    """Apply what the room's light and a cheap camera do to the picture."""
    brightness, warmth = LIGHTS[light]
    tint = brightness * np.array([1 - warmth, 1.0, 1 + warmth])
    image = image * tint.astype(np.float32)
    if light == "uneven":  # a window on one side
        angle = rng.uniform(0, 2 * np.pi)
        x, y = np.meshgrid(np.linspace(-1, 1, WIDTH), np.linspace(-1, 1, HEIGHT))
        window = 1 + 0.4 * (x * np.cos(angle) + y * np.sin(angle))
        image = image * window[..., None].astype(np.float32)

    bend = rng.uniform(-0.03, 0.03)  # straight lines curve slightly, as in real lenses
    lens = np.array([[WIDTH, 0, WIDTH / 2], [0, WIDTH, HEIGHT / 2], [0, 0, 1]], float)
    image = cv2.undistort(image, lens, np.array([bend, 0, 0, 0]))
    image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.4, 1.0))
    grain = rng.standard_normal(image.shape, dtype=np.float32)
    image = image + np.float32(rng.uniform(1.5, 5)) * grain
    image = np.clip(image, 0, 255).astype(np.uint8)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
