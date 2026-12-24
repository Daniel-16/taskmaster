"""Use one blank sheet of A4 paper instead of printed markers.

The sheet lies on its side, long edge towards the camera. Its four corners tell us where
the camera is, just as the four markers do.

The sheet is smaller than the area the arm can work in, so it stands for that area at 4/3
of its size: 21 cm of paper is 28 cm for the arm. A 3 cm bottle cap then becomes 4 cm,
exactly the cubes the arm is used to.

Blank paper cannot say which way round it lies, so we agree on it: THE ROBOT STANDS ON
THE CAMERA'S SIDE. Its left is then simply the left of the picture.

A laptop's camera is so close that the paper's near edge is often below the picture. The
other three sides are then enough. What they cannot tell is how strong the camera's zoom is,
so we assume a typical laptop's, corrected by one clue: the near edge is NOT in view.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .goals import WORK_X, Spot
from .observe import TYPICAL_ZOOM, Camera, Observation, camera_from

SHEET = (0.297, 0.210)  # A4 on its side: width and depth in metres
SCALE = (WORK_X[1] - WORK_X[0]) / SHEET[1]  # 4/3
_SIDE = SCALE * SHEET[0] / 2
#: The paper's corners in the robot's frame, going round like the markers do.
SHEET_CORNERS: dict[int, Spot] = {
    0: (WORK_X[0], +_SIDE),
    1: (WORK_X[0], -_SIDE),
    2: (WORK_X[1], -_SIDE),
    3: (WORK_X[1], +_SIDE),
}
#: The paper must fill at least this share of the picture.
MIN_SHARE = 0.06
#: How far (in pixels) the true edge of the paper may be from the first rough outline.
REACH = 22
#: How much the white must drop across every edge (0 to 1). See ``_sharpness``.
MIN_SHARPNESS = 0.12
#: Size in pixels of the patch around each corner that we keep an eye on, and how far
#: around it we look for it again.
PATCH, SEARCH = 48, 50
#: A patch is recognised if it matches this well (1 = perfectly). Else a hand covers it.
RECOGNISED = 0.7
#: A corner that shifted further than this many pixels has moved.
MOVED = 6
#: What the paper's colour is corrected to (of 255), and the share of it that is darker.
#: The rest sets the light: a person's shadow often covers half of the paper.
WHITE, LIT = 220, 85

ADVICE = (
    "I cannot find the paper: ONE blank A4 sheet, long side towards the camera.",
    "I need its far edge, left and right side in view, with table around. No other paper.",
)

Side = tuple[np.ndarray, np.ndarray]  # the two ends of the part of an edge we can see


@dataclass(frozen=True)
class Paper:
    corners: np.ndarray  # pixels, in the order of SHEET_CORNERS; may be out of view
    camera: Camera


def find_paper(image: np.ndarray) -> Paper | None:
    """Look for a white sheet with straight, sharp edges. None if there is none."""
    height, width = image.shape[:2]
    white = _whiteness(image)
    best, sharpest = None, MIN_SHARPNESS
    # How bright white paper looks depends on the room, so try many dividing lines.
    for level in range(60, 246, 6):
        bright = (white > level).astype(np.uint8)
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if cv2.contourArea(contour) < MIN_SHARE * width * height:
                continue
            found = _visible_sides(contour, width, height)
            if found is None:
                continue
            sides, middle = found
            snapped = _snap_to_edges(white, sides, middle)
            if snapped is None:
                continue
            sides, lines = snapped
            sharpness = _sharpness(white, sides, middle)
            if sharpness <= sharpest:
                continue
            if len(lines) == 4:
                paper = _from_four_sides(lines, width, height)
            else:
                paper = _from_three_sides(sides, lines, width, height)
            if paper is not None:
                best, sharpest = paper, sharpness
    return best


def _visible_sides(
    contour: np.ndarray, width: int, height: int
) -> tuple[list[Side], np.ndarray] | None:
    """The straight sides of a shape, going round, and its middle.

    Where the paper leaves the picture, its outline follows the picture's border. Those
    parts are not sides. We need all four sides, or three of them in a row.
    """
    hull = cv2.convexHull(contour)
    around = cv2.arcLength(hull, True)
    shape = cv2.approxPolyDP(hull, 0.015 * around, True).reshape(-1, 2).astype(float)
    if len(shape) < 4 or cv2.contourArea(contour) < 0.9 * cv2.contourArea(shape.astype(np.float32)):
        return None
    sides: list[Side | None] = []
    points = contour.reshape(-1, 2)
    at_border = ((points < 5) | (points > [width - 6, height - 6])).any(axis=1)
    for a, b in zip(shape, np.roll(shape, -1, axis=0), strict=True):
        along = (b - a) / np.linalg.norm(b - a)
        done, off = (points - a) @ along, np.abs((points - a) @ [along[1], -along[0]])
        close = (done > 0) & (done < np.linalg.norm(b - a)) & (off < 0.02 * around)
        if close.any() and at_border[close].mean() > 0.5:
            sides.append(None)
        elif np.linalg.norm(b - a) > 0.04 * around:  # shorter ones are bent corners
            sides.append((a, b))
    if None in sides:  # start right after a part that is out of view
        gap = max(i for i, side in enumerate(sides) if side is None)
        sides = sides[gap + 1 :] + sides[: gap + 1]
        real = [side for side in sides if side is not None]
        if len(real) == 3 and None in sides[:3]:
            return None  # the three are not in a row
    else:
        real = [side for side in sides if side is not None]
        if len(real) != 4:
            return None
    return (real, shape.mean(axis=0)) if len(real) in (3, 4) else None


def _whiteness(image: np.ndarray) -> np.ndarray:
    """The weakest of blue, green and red. Only white has much of all three.

    An orange table can be as bright as white paper in the shade, but has little blue.
    """
    return cv2.GaussianBlur(image, (5, 5), 0).min(axis=2)


def _outward(side: Side, middle: np.ndarray) -> np.ndarray:
    """The direction pointing straight away from the paper at this side."""
    a, b = side
    along = (b - a) / np.linalg.norm(b - a)
    outward = np.array([along[1], -along[0]])
    return outward if outward @ (a - middle) > 0 else -outward


def _snap_to_edges(
    white: np.ndarray, sides: list[Side], middle: np.ndarray
) -> tuple[list[Side], list[np.ndarray]] | None:
    """Pull a rough outline onto the exact edges of the paper.

    A shadow over a corner bends the rough outline there. So along each side we look a
    little inwards and outwards for the place where the white ends most suddenly, and lay
    a straight line through those places.
    """
    height, width = white.shape
    steps = np.arange(-REACH, REACH + 1)  # negative = inside the outline
    lines: list[np.ndarray] = []
    for _ in range(2):  # the second time from a better start
        snapped, lines = [], []
        for a, b in sides:
            points = a + np.linspace(0.04, 0.96, 80)[:, None] * (b - a)
            places = points[:, None] + steps[:, None] * _outward((a, b), middle)
            x, y = places.round().astype(int).transpose(2, 0, 1)
            x, y = x.clip(0, width - 1), y.clip(0, height - 1)
            # The logarithm makes a drop in the shade count as much as one in the light.
            level = np.log(white[y, x].astype(np.float32) + 8)
            drop = level[:, :-6] - level[:, 6:]
            # The end of the table, just behind the paper, may be an even clearer edge.
            # But that one has table on its inner side, not paper.
            paper = np.median(level[:, :8], axis=1)[:, None]
            drop[level[:, :-6] < paper - 0.35] = 0
            exact = places[np.arange(len(points)), drop.argmax(axis=1) + 3]
            clear = drop.max(axis=1) > 0.1
            if clear.sum() < 20:
                return None
            line = _line_through(exact[clear].astype(np.float32))
            normal = line[:2]
            ends = [p - (normal @ p - line[2]) * normal for p in (a, b)]
            snapped.append((ends[0], ends[1]))
            lines.append(line)
        sides = snapped
    return sides, lines


def _line_through(points: np.ndarray) -> np.ndarray:
    """a*x + b*y = c, ignoring stray points."""
    for _ in range(3):
        dx, dy, x, y = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        line = np.array([dy, -dx, dy * x - dx * y])
        off = np.abs(points @ line[:2] - line[2])
        points = points[off <= max(2.0, 1.5 * float(np.median(off)))]
    return line


def _sharpness(white: np.ndarray, sides: list[Side], middle: np.ndarray) -> float:
    """How suddenly the white ends just outside this outline, at its worst places.

    0 = not at all, 1 = from white to black. This finds the true edge of the paper: a
    shadow lying across the paper also ends somewhere, but softly.
    """
    height, width = white.shape
    worst = 1.0
    for a, b in sides:
        points = a + np.linspace(0.03, 0.97, 60)[:, None] * (b - a)
        step = 4 * _outward((a, b), middle)
        inner, outer = (points - step).round().astype(int), (points + step).round().astype(int)
        both = np.hstack([inner, outer])
        known = ((both >= 0) & (both < [width, height, width, height])).all(axis=1)
        if known.sum() < 20:
            return 0.0  # it runs along the border of the picture
        within = white[inner[known, 1], inner[known, 0]].astype(float)
        beyond = white[outer[known, 1], outer[known, 0]].astype(float)
        drop = (within - beyond) / np.maximum(within, 1)
        worst = min(worst, float(np.percentile(drop, 10)))
    return worst


def crossing(first: np.ndarray, second: np.ndarray) -> np.ndarray | None:
    """Where two lines a*x + b*y = c meet, or None if they (almost) never do."""
    sides = np.array([first[:2], second[:2]])
    if abs(np.linalg.det(sides)) < 0.05:  # less than about 3 degrees apart
        return None
    return np.linalg.solve(sides, [first[2], second[2]])


def _from_four_sides(lines: list[np.ndarray], width: int, height: int) -> Paper | None:
    met = [crossing(p, q) for p, q in zip(np.roll(lines, 1, axis=0), lines, strict=True)]
    if any(corner is None for corner in met):
        return None
    return _which_way_round(np.array(met), width, height)


def _from_three_sides(
    sides: list[Side], lines: list[np.ndarray], width: int, height: int
) -> Paper | None:
    """The camera, when the near edge of the paper is below the picture."""
    one, far, other = lines
    first, second = crossing(one, far), crossing(far, other)
    if first is None or second is None:
        return None
    left, right = (one, other) if first[0] < second[0] else (other, one)
    far_left, far_right = sorted((first, second), key=lambda corner: corner[0])
    heights = [(a[1] + b[1]) / 2 for a, b in sides]
    if heights[1] >= min(heights[0], heights[2]) or far_right[0] - far_left[0] < abs(
        far_right[1] - far_left[1]
    ):
        return None  # what is missing is not the near edge
    for zoom in np.arange(TYPICAL_ZOOM, 0.6, -0.01):
        camera = _camera_from_three(left, right, far_left, far_right, zoom, width, height)
        if camera is None:
            continue
        corners = camera.to_pixels([(*spot, 0.0) for spot in SHEET_CORNERS.values()])
        near = corners[0] + np.linspace(0, 1, 40)[:, None] * (corners[1] - corners[0])
        if not ((near[:, 0] > 0) & (near[:, 0] < width) & (near[:, 1] < height)).any():
            return Paper(corners, camera)
    return None


def _camera_from_three(
    left: np.ndarray,
    right: np.ndarray,
    far_left: np.ndarray,
    far_right: np.ndarray,
    zoom: float,
    width: int,
    height: int,
) -> Camera | None:
    """The paper's left and right sides are parallel, but meet in the picture, like rails.

    The point where they meet shows the direction "away from us". The far edge is at
    right angles to it and has a known length, which settles the rest.
    """
    matrix = np.array([[zoom * width, 0, width / 2], [0, zoom * width, height / 2], [0, 0, 1]])
    back = np.linalg.inv(matrix)
    away = back @ np.cross([*left[:2], -left[2]], [*right[:2], -right[2]])
    away /= np.linalg.norm(away)
    if away[2] - away[1] < 0:  # it points up and into the picture
        away = -away
    ray_left, ray_right = back @ [*far_left, 1.0], back @ [*far_right, 1.0]
    if abs(ray_right @ away) < 1e-9:
        return None
    ratio = (ray_left @ away) / (ray_right @ away)
    if ratio <= 0:
        return None
    scale = 2 * _SIDE / np.linalg.norm(ratio * ray_right - ray_left)
    corner = scale * ray_left
    leftward = (corner - scale * ratio * ray_right) / (2 * _SIDE)
    rotation = np.column_stack([away, leftward, np.cross(away, leftward)])
    translation = corner - rotation @ np.array([*SHEET_CORNERS[3], 0.0])
    if (-rotation.T @ translation)[2] <= 0:
        return None  # that would be a camera under the table
    return Camera(matrix, rotation, translation)


def _which_way_round(corners: np.ndarray, width: int, height: int) -> Paper | None:
    """Match the corners to the paper's. The robot's edge is the one nearest the camera."""
    sides = np.roll(corners, -1, axis=0) - corners
    if sides[0][0] * sides[1][1] - sides[0][1] * sides[1][0] > 0:
        corners = corners[::-1]  # always go round the same way
    points = np.array([[*spot, 0.0] for spot in SHEET_CORNERS.values()])
    best = None
    for turn in range(4):
        pixels = np.roll(corners, turn, axis=0)
        across, up = pixels[1] - pixels[0], pixels[2] - pixels[1]
        # The robot's edge is the lower one and runs from left to right. Without this rule,
        # a sheet standing upright could pass for one on its side.
        if across[0] <= abs(across[1]) or up[1] >= 0:
            continue
        fit = camera_from(points, pixels, width, height)
        if fit is not None and (best is None or fit[0] < best[0]):
            best = fit[0], Paper(pixels, fit[1])
    return best[1] if best else None


class PaperTable:
    """Knows where the paper is, and corrects the light by looking at it."""

    #: Nothing is whiter than paper, so a patch that got brighter is just light: the
    #: person's shadow moved away.
    brightest_light = 2.6
    white: int | None = WHITE

    def __init__(self) -> None:
        self._paper: Paper | None = None
        self._corners: list[tuple[int, int, np.ndarray]] = []  # left, top, how it looked

    def remember(self, image: np.ndarray) -> np.ndarray | None:
        """Learn where the paper is. Returns the picture in corrected colours."""
        paper = find_paper(image)
        if paper is None:
            return None
        self._keep(paper, image)
        return self.tidy(image, Observation(camera=paper.camera))

    def _keep(self, paper: Paper, image: np.ndarray) -> None:
        self._paper = paper
        white, self._corners = _whiteness(image), []
        height, width = white.shape
        for x, y in paper.corners.round().astype(int):
            left, top = x - PATCH // 2, y - PATCH // 2
            if 0 <= left <= width - PATCH and 0 <= top <= height - PATCH:
                look = white[top : top + PATCH, left : left + PATCH].copy()
                self._corners.append((int(left), int(top), look))

    def find(self, image: np.ndarray) -> Observation:
        seen = Observation(frame=SHEET_CORNERS)
        shifted, hidden = self._check_corners(image) if self._paper else (0, 0)
        if self._paper is None:
            paper = find_paper(image)
            seen.camera = paper.camera if paper else None
        else:
            if shifted >= 2 or hidden >= min(3, len(self._corners)):
                again = find_paper(image)  # it was moved, or hands are in the way
                if again is not None:
                    self._keep(again, image)
                else:
                    seen.problems.append("The paper or the camera has moved.")
            if not seen.problems:
                seen.camera = self._paper.camera
        if seen.camera is None:
            seen.problems.extend(ADVICE)
        return seen

    def tidy(self, image: np.ndarray, seen: Observation) -> np.ndarray:
        """Undo the webcam's light adjustments: the best-lit part of the paper is white."""
        assert seen.camera is not None
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        inside = np.zeros(image.shape[:2], np.uint8)
        corners = seen.camera.to_pixels([(*spot, 0.0) for spot in SHEET_CORNERS.values()])
        cv2.fillConvexPoly(inside, corners.round().astype(np.int32), 1)
        light = np.percentile(blurred[::4, ::4][inside[::4, ::4] > 0], LIT, axis=0)
        table = np.arange(256)[:, None] * (WHITE / np.maximum(light, 1))
        return cv2.LUT(blurred, np.clip(table, 0, 255).astype(np.uint8)[:, None, :])

    def _check_corners(self, image: np.ndarray) -> tuple[int, int]:
        """Look for each corner near its old place: how many shifted, how many are hidden."""
        white = _whiteness(image)
        shifted = hidden = 0
        for left, top, look in self._corners:
            x, y = max(left - SEARCH, 0), max(top - SEARCH, 0)
            around = white[y : top + PATCH + SEARCH, x : left + PATCH + SEARCH]
            # This way of matching ignores brightness, so shadows do not matter much.
            match = cv2.matchTemplate(around, look, cv2.TM_CCOEFF_NORMED)
            _, score, _, (found_x, found_y) = cv2.minMaxLoc(match)
            if score < RECOGNISED:
                hidden += 1
            elif np.hypot(x + found_x - left, y + found_y - top) > MOVED:
                shifted += 1
        return shifted, hidden
