"""Camera image -> block positions in the robot's frame.

How a flat picture becomes positions on a table, in four steps:

1. MARKERS. Four printed ArUco markers (black squares that computers find easily,
   each carrying a number) are taped at known places. Finding them tells us which
   pixel matches which point on the table.
2. CAMERA. From those four matches we work out where the camera is and how strong
   its zoom is. Then any pixel can be traced back along a straight line to the table.
3. COLOURS. Blocks are found by colour. Room light tints everything, so we first
   look at the white paper of the markers and correct the picture until it is white.
4. HEIGHT. A block is 4 cm tall, so its middle floats above the table. Tracing its
   pixels down to the table surface would land behind the block, so we stop the
   line 2 cm up instead.

LEFT ALWAYS MEANS THE ROBOT'S LEFT. The robot stands at the edge between markers 0
and 1 and looks towards markers 2 and 3. If you sit opposite it, its left is your
right.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from .goals import BLOCK_SIZE, BOWL, BOWL_RADIUS, WORK_X, WORK_Y, Spot, nice

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKER_SIZE = 0.05  # printed size in metres; only for the sheet, not for the maths
#: Marker number -> where its CENTRE goes, in the robot's frame (metres). They sit 8 cm
#: outside the work area, so a block at its edge does not hide one from a low camera.
MARKERS: dict[int, Spot] = {
    0: (0.26, +0.40),
    1: (0.26, -0.40),
    2: (0.70, -0.40),
    3: (0.70, +0.40),
}
CORNER_NAMES = {
    0: "robot's side, robot's left",
    1: "robot's side, robot's right",
    2: "far side, robot's right",
    3: "far side, robot's left",
}
#: Hue on OpenCV's 0-179 colour wheel. The printed "bowl" is magenta because wooden
#: tables and skin are orange-ish, which would be mistaken for yellow.
HUES = {"red_cube": 0, "green_cube": 65, "blue_cube": 113, BOWL: 150}
HUE_TOLERANCE = 15
MIN_SATURATION = 90  # of 255; greys, whites and pale wood are below this
MIN_BRIGHTNESS = 35
#: A blob's size may differ from what we expect of a block by at most this factor.
SIZE_FACTOR = 2.5
#: Zoom to assume when the picture cannot tell us: typical for a laptop webcam.
TYPICAL_ZOOM = 0.9
#: How badly the markers may line up, as a share of the picture's width. Measured on
#: pretend pictures: correct tables stay under 0.002, and a sheet started from the
#: wrong corner is over 0.013. (One marker a few centimetres off is NOT caught.)
MAX_MISMATCH = 0.007


class CameraError(RuntimeError):
    """The camera cannot be opened or stopped sending pictures."""


@dataclass(frozen=True)
class Camera:
    """Where the camera is and how it projects the world onto its picture."""

    matrix: np.ndarray  # 3x3: zoom and picture centre
    rotation: np.ndarray  # 3x3: table axes -> camera axes
    translation: np.ndarray  # where the table's origin is, seen from the camera

    def to_pixels(self, points: Iterable[tuple[float, float, float]]) -> np.ndarray:
        """Table points (x, y, height) -> pixels, one row each."""
        in_camera = np.array(list(points), float) @ self.rotation.T + self.translation
        pixels = in_camera @ self.matrix.T
        return pixels[:, :2] / pixels[:, 2:]

    def to_table(self, pixel: Iterable[float], height: float = 0.0) -> Spot:
        """Trace a pixel's line of sight until it is ``height`` above the table."""
        direction = self.rotation.T @ np.linalg.solve(self.matrix, np.array([*pixel, 1.0]))
        eye = -self.rotation.T @ self.translation
        steps = (height - eye[2]) / direction[2]
        x, y, _ = eye + steps * direction
        return float(x), float(y)


@dataclass
class Observation:
    """What was seen. ``problems`` are sentences that can be shown to a person."""

    layout: dict[str, Spot] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    markers: dict[int, np.ndarray] = field(default_factory=dict)  # corner pixels
    outlines: dict[str, np.ndarray] = field(default_factory=dict)  # blob outlines
    camera: Camera | None = None
    #: The four known points on the table: the markers, or the corners of the paper.
    frame: dict[int, Spot] = field(default_factory=lambda: MARKERS)


def observe(image: np.ndarray) -> Observation:
    """Find everything on the table in one colour picture (OpenCV's BGR order)."""
    seen = Observation()
    seen.markers = find_markers(image)
    missing = [i for i in MARKERS if i not in seen.markers]
    if missing:
        names = ", ".join(f"{i} ({CORNER_NAMES[i]})" for i in missing)
        seen.problems.append(f"I cannot see marker {names}. All four must be in view.")
        if len(missing) == len(MARKERS):
            seen.problems.append("If your webcam mirrors its picture, turn mirroring off.")
        return seen
    seen.camera = find_camera(seen.markers, image.shape[1], image.shape[0])
    if seen.camera is None:
        seen.problems.append("The markers are in the wrong places. Check their numbers.")
        return seen

    hsv = cv2.cvtColor(correct_colours(image, seen.markers), cv2.COLOR_BGR2HSV)
    area = work_area_mask(seen.camera, image.shape[:2])
    for name in HUES:
        found = _find_blobs(hsv, area, name, seen.camera)
        if not found:
            what = "bowl disc" if name == BOWL else f"{nice(name)} block"
            seen.problems.append(f"I cannot see the {what}.")
            continue
        if len(found) > 1:
            seen.problems.append(f"I see {len(found)} {nice(name)} things and used the largest.")
        seen.outlines[name], seen.layout[name] = found[0]
    return seen


# --------------------------------------------------------------------------- #
# Steps 1 and 2: markers and camera
# --------------------------------------------------------------------------- #


def find_markers(image: np.ndarray) -> dict[int, np.ndarray]:
    """Marker number -> its four corner pixels.

    We search an enlarged copy and read each printed square at 8 pixels. Without
    this, markers at the far end of a slanted view are too small to read.
    """
    enlarge = 2
    settings = cv2.aruco.DetectorParameters()
    settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    settings.perspectiveRemovePixelPerCell = 8
    detector = cv2.aruco.ArucoDetector(DICTIONARY, settings)
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grey = cv2.resize(grey, None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
    corners, ids, _ = detector.detectMarkers(grey)
    if ids is None:
        return {}
    pairs = zip(np.ravel(ids), corners, strict=True)
    # Back to the original's pixels. The halves are because pixel 0 is centred at 0.
    return {
        int(i): (np.reshape(c, (4, 2)) + 0.5) / enlarge - 0.5 for i, c in pairs if int(i) in MARKERS
    }


def centre_of(corners: np.ndarray) -> np.ndarray:
    """Where the square's diagonals cross: its true centre, even seen at an angle.

    Using only centres means it does not matter how each marker is turned when it
    is taped down.
    """
    a, b, c, d = corners
    steps = np.linalg.solve(np.column_stack([c - a, b - d]), b - a)
    return a + steps[0] * (c - a)


def find_camera(markers: dict[int, np.ndarray], width: int, height: int) -> Camera | None:
    """Work out the camera's position and zoom, or None if the markers are misplaced."""
    pixels = np.array([centre_of(markers[i]) for i in MARKERS])
    points = np.array([[*MARKERS[i], 0.0] for i in MARKERS])
    fit = camera_from(points, pixels, width, height)
    return fit[1] if fit else None


def camera_from(
    points: np.ndarray, pixels: np.ndarray, width: int, height: int
) -> tuple[float, Camera] | None:
    """The camera that sees four table ``points`` at ``pixels``, and how badly it fits.

    A webcam does not tell us its zoom, so we try many. For each, we compute where
    the camera would have to be and check how well the markers line up.
    """
    if not _in_order(pixels):
        return None
    tries: list[tuple[float, float, Camera]] = []
    for zoom in np.arange(0.5, 2.01, 0.025):
        matrix = np.array([[zoom * width, 0, width / 2], [0, zoom * width, height / 2], [0, 0, 1]])
        ok, turn, shift = cv2.solvePnP(points, pixels, matrix, None, flags=cv2.SOLVEPNP_IPPE)
        if ok:
            camera = Camera(matrix, cv2.Rodrigues(turn)[0], shift.ravel())
            miss = float(np.sqrt(np.mean((camera.to_pixels(points) - pixels) ** 2)))
            tries.append((miss, float(zoom), camera))
    if not tries:
        return None
    # From straight above every zoom fits equally well (close and wide looks just
    # like far and narrow). Among near-equal fits take the most typical webcam.
    best = min(miss for miss, _, _ in tries)
    if best > MAX_MISMATCH * width:
        return None
    good = [t for t in tries if t[0] <= best + 0.3]
    return best, min(good, key=lambda t: abs(t[1] - TYPICAL_ZOOM))[2]


def _in_order(pixels: np.ndarray) -> bool:
    """Going 0, 1, 2, 3 must always turn the same way, as it does on the table."""
    sides = np.roll(pixels, -1, axis=0) - pixels
    following = np.roll(sides, -1, axis=0)
    turns = sides[:, 0] * following[:, 1] - sides[:, 1] * following[:, 0]
    return bool(np.all(turns < 0))


# --------------------------------------------------------------------------- #
# Steps 3 and 4: colours and height
# --------------------------------------------------------------------------- #


def correct_colours(image: np.ndarray, markers: dict[int, np.ndarray]) -> np.ndarray:
    """Remove the tint of the room's light, using the markers' paper as "white"."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    whites = []
    for corners in markers.values():
        mask = np.zeros(grey.shape, np.uint8)
        cv2.fillConvexPoly(mask, corners.round().astype(np.int32), 255)
        inside = image[mask > 0]
        if len(inside):
            bright = grey[mask > 0] >= np.percentile(grey[mask > 0], 90)
            whites.append(np.median(inside[bright], axis=0))
    white = np.maximum(np.mean(whites, axis=0), 1.0)
    # A lookup table gives every pixel the same answer as multiplying, but much faster.
    table = np.clip(np.arange(256)[:, None] * (220.0 / white), 0, 255).astype(np.uint8)
    return cv2.LUT(image, table[:, None, :])


def work_area_mask(
    camera: Camera, shape: tuple[int, int], frame: dict[int, Spot] | None = None
) -> np.ndarray:
    """Ignore anything off the table area, such as a red jumper.

    The area is the arm's work area, or the inside of ``frame`` if that is given.
    """
    pad = BLOCK_SIZE
    xs, ys = (WORK_X[0] - pad, WORK_X[1] + pad), (WORK_Y[0] - pad, WORK_Y[1] + pad)
    if frame is not None:
        corners = np.array(list(frame.values()))
        xs, ys = np.array([corners.min(axis=0), corners.max(axis=0)]).T
    box = [(x, y, z) for x in xs for y in ys for z in (0.0, BLOCK_SIZE)]
    hull = cv2.convexHull(camera.to_pixels(box).round().astype(np.int32))
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def _find_blobs(
    hsv: np.ndarray, area: np.ndarray, name: str, camera: Camera
) -> list[tuple[np.ndarray, Spot]]:
    """Blobs of the right colour and a believable size, largest first."""
    away = np.abs(hsv[..., 0].astype(int) - HUES[name])
    right_hue = np.minimum(away, 180 - away) <= HUE_TOLERANCE  # the wheel wraps around
    strong = (hsv[..., 1] >= MIN_SATURATION) & (hsv[..., 2] >= MIN_BRIGHTNESS)
    mask = (right_hue & strong & (area > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop specks

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    height = 0.0 if name == BOWL else BLOCK_SIZE / 2  # the disc is flat paper
    found = []
    for contour in contours:
        # The hull fills in the bite a block takes out of the disc it stands on.
        hull = cv2.convexHull(contour)
        moments = cv2.moments(hull)
        if moments["m00"] <= 0:
            continue
        centre = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        spot = camera.to_table(centre, height)
        expected = cv2.contourArea(cv2.convexHull(_silhouette(name, spot, camera)))
        if expected / SIZE_FACTOR <= moments["m00"] <= expected * SIZE_FACTOR:
            found.append((moments["m00"], hull, spot))
    found.sort(key=lambda f: -f[0])
    return [(hull, spot) for _, hull, spot in found]


def _silhouette(name: str, spot: Spot, camera: Camera) -> np.ndarray:
    """The pixels we would expect a block, or the disc, at ``spot`` to cover."""
    x, y = spot
    if name == BOWL:
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = [(x + BOWL_RADIUS * np.cos(a), y + BOWL_RADIUS * np.sin(a), 0.0) for a in angles]
        return camera.to_pixels(ring).astype(np.float32)
    h = BLOCK_SIZE / 2
    corners = [(x + i, y + j, z) for i in (-h, h) for j in (-h, h) for z in (0.0, BLOCK_SIZE)]
    return camera.to_pixels(corners).astype(np.float32)


# --------------------------------------------------------------------------- #
# Showing a person what was seen
# --------------------------------------------------------------------------- #


def side_note(camera: Camera) -> str:
    """Whose left it is, and where that is in this very picture."""
    middle = (sum(WORK_X) / 2, 0.0, 0.0)
    here, leftward = camera.to_pixels([middle, (middle[0], 0.1, 0.0)])
    dx, dy = leftward - here
    if abs(dx) >= abs(dy):
        where = "RIGHT" if dx > 0 else "LEFT"
    else:
        where = "BOTTOM" if dy > 0 else "TOP"
    return f"Left = the ROBOT'S left, which is the {where} of this picture"


def write_text(
    image: np.ndarray, text: str, at: tuple[int, int], colour: tuple[int, int, int]
) -> None:
    """Text on a dark box, so it can be read on any background."""
    font, size = cv2.FONT_HERSHEY_SIMPLEX, 0.55
    (width, height), below = cv2.getTextSize(text, font, size, 1)
    x, y = max(at[0], 2), max(at[1], height + 4)
    cv2.rectangle(image, (x - 2, y - height - 3), (x + width + 2, y + below), (30, 30, 30), -1)
    cv2.putText(image, text, (x, y), font, size, colour, 1, cv2.LINE_AA)


def draw_overlay(image: np.ndarray, seen: Observation) -> np.ndarray:
    """A copy of the picture with everything we detected drawn on it."""
    out = image.copy()
    white, yellow = (255, 255, 255), (0, 230, 255)

    def write(text: str, at: tuple[int, int], colour: tuple[int, int, int] = white) -> None:
        write_text(out, text, at, colour)

    for number, corners in seen.markers.items():
        cv2.polylines(out, [corners.round().astype(np.int32)], True, yellow, 2)
        write(str(number), tuple(int(v) for v in corners.mean(axis=0)), yellow)
    lines = []
    if seen.camera is not None:
        box = [(x, y, 0.0) for x, y in seen.frame.values()]
        cv2.polylines(out, [seen.camera.to_pixels(box).round().astype(np.int32)], True, yellow, 1)
        lines.append(side_note(seen.camera))
    for name, outline in seen.outlines.items():
        cv2.polylines(out, [outline], True, white, 2)
        x, y = seen.layout[name]
        corner = outline.reshape(-1, 2).min(axis=0)
        write(f"{nice(name)} {x:.2f}, {y:+.2f}", (int(corner[0]), int(corner[1]) - 6))
    if seen.camera is not None:  # last, so that no label covers it
        edge = seen.frame[0][0]  # the edge the robot stands at
        for x in np.arange(edge, edge + 0.2, 0.01):  # further away if that is out of view
            start, end = seen.camera.to_pixels([(x, -0.08, 0.0), (x, 0.08, 0.0)])
            if max(start[1], end[1]) < out.shape[0] - 80:
                break
        tip = tuple(int(v) for v in end)
        cv2.arrowedLine(out, tuple(int(v) for v in start), tip, yellow, 3, tipLength=0.2)
        write("robot's left", tip, yellow)
    for row, line in enumerate(lines + seen.problems):
        write(line, (10, 24 + 24 * row), white if row < len(lines) else (80, 80, 255))
    return out


# --------------------------------------------------------------------------- #
# The webcam
# --------------------------------------------------------------------------- #

SPACE, QUIT = ord(" "), (ord("q"), 27)  # 27 is Escape


def open_webcam(index: int) -> Callable[[], np.ndarray]:
    """Open a webcam and return a function that takes one picture."""
    webcam = cv2.VideoCapture(index)
    if not webcam.isOpened():
        raise CameraError(
            f"No webcam at number {index}. Is it plugged in, or in use by another "
            "program? If you have several, try --camera 1."
        )
    # Many webcams send small pictures unless asked, and then far markers are unreadable.
    webcam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def read() -> np.ndarray:
        ok, frame = webcam.read()
        if not ok or frame is None:
            raise CameraError("The webcam stopped sending pictures.")
        return frame

    return read


def show_window(picture: np.ndarray) -> None:
    try:
        cv2.imshow("Taskmaster", picture)
    except cv2.error as error:
        raise CameraError("I cannot open a window here. Is there a screen?") from error


def wait_for_key() -> int:
    return cv2.waitKey(30)


def capture(
    title: str,
    read: Callable[[], np.ndarray],
    show: Callable[[np.ndarray], None],
    key: Callable[[], int],
) -> Observation | None:
    """Show live detections until SPACE takes the picture. None means "quit".

    A picture without all four markers is refused, as it would be meaningless.
    ``read``, ``show`` and ``key`` are passed in so this can be tested without a
    camera, a window or a person.
    """
    while True:
        frame = read()
        seen = observe(frame)
        picture = draw_overlay(frame, seen)
        prompt = f"{title}: SPACE = take picture, q = quit"
        write_text(picture, prompt, (10, frame.shape[0] - 14), (255, 255, 255))
        show(picture)
        pressed = key() & 0xFF
        if pressed in QUIT:
            return None
        if pressed == SPACE and seen.camera is not None:
            return seen


# --------------------------------------------------------------------------- #
# The sheet to print
# --------------------------------------------------------------------------- #


def write_marker_sheet(path: Path) -> None:
    """A two-page A4 PDF: four markers to cut out, and the magenta "bowl" disc."""
    from matplotlib.backends.backend_pdf import PdfPages

    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        for page in marker_pages():
            pdf.savefig(page)


def marker_pages() -> list[Figure]:
    """The pages, drawn in centimetres so they print at true size."""
    markers, axes = _blank_page()
    axes.text(1.5, 28.2, "Taskmaster markers", fontsize=15, weight="bold")
    axes.text(1.5, 27.5, "Print at 100% (no 'fit to page'). Cut along the dashed lines.")
    size = MARKER_SIZE * 100
    for number, (left, bottom) in enumerate([(2.5, 18.5), (12, 18.5), (2.5, 8.5), (12, 8.5)]):
        cells = cv2.aruco.generateImageMarker(DICTIONARY, number, 6)  # 6 x 6 squares
        axes.imshow(
            cells,
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest",
            extent=(left, left + size, bottom, bottom + size),
        )
        cut = Rectangle(
            (left - 1, bottom - 2), size + 2, size + 3, fill=False, linestyle="--", color="grey"
        )
        axes.add_patch(cut)
        axes.text(left, bottom - 0.8, f"{number}: {CORNER_NAMES[number]}", fontsize=8)
        x, y = MARKERS[number]
        axes.text(left, bottom - 1.4, f"centre at x={x:.2f} m, y={y:+.2f} m", fontsize=7)
    width = (MARKERS[0][1] - MARKERS[1][1]) * 100
    depth = (MARKERS[2][0] - MARKERS[1][0]) * 100
    axes.text(
        1.5,
        1.6,
        f"Tape them in a rectangle, measuring between marker CENTRES:\n"
        f"0 to 1 and 3 to 2: {width:.0f} cm.   1 to 2 and 0 to 3: {depth:.0f} cm.\n"
        "Both diagonals must be equal. Going round: 0, 1, 2, 3. They may be turned any way.",
        fontsize=9,
    )
    axes.plot([2.5, 12.5], [4.6, 4.6], color="black")
    axes.text(2.5, 4.8, "This line must measure 10 cm", fontsize=8)

    disc, axes = _blank_page()
    axes.add_patch(Circle((10.5, 16), BOWL_RADIUS * 100, color="#d0008f"))
    axes.text(1.5, 28.2, 'The "bowl"', fontsize=15, weight="bold")
    axes.text(1.5, 27.2, "Print in colour, cut out, lay flat anywhere in the work area.")
    return [markers, disc]


def _blank_page() -> tuple[Figure, Any]:
    page = Figure(figsize=(21 / 2.54, 29.7 / 2.54))  # A4
    axes = page.add_axes((0, 0, 1, 1))
    axes.axis("off")
    axes.set(xlim=(0, 21), ylim=(0, 29.7), autoscale_on=False)
    return page, axes
