"""Recognise any three everyday objects after seeing each of them once.

No special cubes and no trained model. It works like a "spot the difference" puzzle:

1. EMPTY TABLE. On paper we know what it looks like: white. A table with markers can have
   any colour, so there we first photograph it empty.
2. DIFFERENCE. From then on, whatever differs from the empty table is a thing. A shadow
   also differs, but it only makes the table darker without changing its colour, so
   shadows can be told apart and dropped.
3. LOOKS. When a thing is put down for the first time, remember which colours it has and
   in what proportion, and its size. A striped box and a plain one then differ, even if
   both are partly red.
4. WHO IS WHO. Later, try every way of giving the names to what is on the table, and keep
   the one where the looks agree best.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import cv2
import numpy as np

from .goals import Spot
from .observe import (
    CORNER_NAMES,
    MARKERS,
    Camera,
    Observation,
    centre_of,
    correct_colours,
    find_camera,
    find_markers,
    work_area_mask,
)
from .paper import PaperTable

#: A pixel belongs to a thing if red, green or blue differs this much from the table.
DIFFERENT = 28
#: A shadow leaves at least this share of the light. Measured on a real desk: 0.49 to 0.62.
DARKEST_SHADOW = 0.35
#: It takes almost equal shares of red, green and blue. How unequal they may be, compared
#: to their mean. In two real photos of one desk: up to 0.37 (a warm lamp and a cool laptop
#: screen do not cast the same shadow). Bottle caps there: 0.53 and more.
SHADOW_TINT = 0.44
#: Things may be this wide (radius in metres). Bigger is a hand; smaller is dirt.
RADII = (0.008, 0.055)
#: Two things whose looks differ less than this would be mixed up (0 same, 1 unlike).
TOO_ALIKE = 0.25
#: Something this unlike everything we know is not one of the things.
STRANGER = 0.80
#: Pixels at the edge of the paper to ignore, as they are half table.
EDGE = 9
#: Markers further than this from where they were (in pixels) mean the camera moved.
CAMERA_MOVED = 6.0

#: Colours weaker than this (0 grey, 60 vivid) are called black, grey or white.
COLOURLESS = 14.0
_NAMED_COLOURS = {  # blue, green, red
    "red": (45, 40, 190),
    "orange": (30, 125, 235),
    "yellow": (40, 210, 235),
    "green": (60, 150, 50),
    "blue": (170, 90, 35),
    "purple": (140, 50, 110),
    "pink": (175, 120, 235),
    "brown": (45, 75, 110),
    "black": (35, 35, 35),
    "grey": (125, 125, 125),
    "white": (235, 235, 235),
}


def _lab(colours: np.ndarray) -> np.ndarray:
    """A colour space in which distance is roughly how different colours look to us."""
    pixels = np.asarray(colours, np.float32).reshape(-1, 1, 3) / 255
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB).reshape(-1, 3)


def colour_name(colour: np.ndarray) -> str:
    """The everyday name of this blue-green-red colour.

    Hue decides, as pale blue and navy are both "blue" to a person. How light it is only
    settles close calls, such as orange or brown.
    """
    names = {name: _lab(np.array(bgr))[0] for name, bgr in _NAMED_COLOURS.items()}
    light, *tint = _lab(colour)[0]
    if np.hypot(*tint) < COLOURLESS:
        return min(("black", "grey", "white"), key=lambda name: abs(names[name][0] - light))

    def apart(name: str) -> float:
        its_light, *its_tint = names[name]
        hue = np.subtract(tint / np.hypot(*tint), its_tint / np.hypot(*its_tint))
        return 50 * float(np.hypot(*hue)) + 0.3 * abs(its_light - light)

    return min((n for n in names if n not in ("black", "grey", "white")), key=apart)


@dataclass(frozen=True)
class Looks:
    """How a patch of picture looks: which colours, and how much of each."""

    tints: np.ndarray  # shares over a small colour chart, ignoring brightness
    shades: np.ndarray  # shares over dark ... light

    @classmethod
    def of(cls, pixels: np.ndarray) -> Looks:
        light, a, b = _lab(pixels).T
        tints, _, _ = np.histogram2d(a, b, bins=16, range=((-80, 80), (-80, 80)))
        shades, _ = np.histogram(light, bins=10, range=(0, 100))
        # Blurring lets a slightly different light still match.
        soft_tints = cv2.GaussianBlur(tints.astype(np.float32), (0, 0), 0.9)
        soft_shades = cv2.GaussianBlur(shades.astype(np.float32).reshape(1, -1), (0, 0), 1.2)
        return cls(soft_tints / soft_tints.sum(), soft_shades.ravel() / soft_shades.sum())

    def unlike(self, other: Looks) -> float:
        """0 = the same, 1 = nothing in common."""
        tint = 1 - float(np.sqrt(self.tints * other.tints).sum())
        shade = 1 - float(np.sqrt(self.shades * other.shades).sum())
        return max(tint, 0.7 * shade)


@dataclass(frozen=True)
class Thing:
    name: str
    looks: Looks
    colour: tuple[float, float, float]  # red, green, blue from 0 to 1
    radius: float  # metres
    height: float
    first_spot: Spot


@dataclass(frozen=True)
class Blob:
    """A patch that differs from the empty table."""

    outline: np.ndarray
    centre: tuple[float, float]
    pixels: np.ndarray


class MarkerTable:
    """Finds the table by its four printed markers."""

    brightest_light = 1.0  # a brighter patch is a pale thing on the darker table
    white: int | None = None  # a table can have any colour

    def __init__(self) -> None:
        self._centres: np.ndarray | None = None

    def remember(self, image: np.ndarray) -> np.ndarray | None:
        """Learn where the markers are. Returns the picture in corrected colours."""
        seen = Observation(markers=find_markers(image))
        if set(seen.markers) != set(MARKERS):
            return None
        self._centres = np.array([centre_of(seen.markers[i]) for i in MARKERS])
        return self.tidy(image, seen)

    def find(self, image: np.ndarray) -> Observation:
        seen = Observation(markers=find_markers(image))
        missing = [i for i in MARKERS if i not in seen.markers]
        if missing:
            names = ", ".join(f"{i} ({CORNER_NAMES[i]})" for i in missing)
            seen.problems.append(f"I cannot see marker {names}. All four must be in view.")
            return seen
        if self._centres is not None:
            now = np.array([centre_of(seen.markers[i]) for i in MARKERS])
            if np.linalg.norm(now - self._centres, axis=1).max() > CAMERA_MOVED:
                seen.problems.append("The camera has moved. Put it back, or start again.")
                return seen
        seen.camera = find_camera(seen.markers, image.shape[1], image.shape[0])
        if seen.camera is None:
            seen.problems.append("The markers are in the wrong places. Check their numbers.")
        return seen

    def tidy(self, image: np.ndarray, seen: Observation) -> np.ndarray:
        """Same white paper, same picture: cancels the webcam's own light adjustments."""
        return cv2.GaussianBlur(correct_colours(image, seen.markers), (5, 5), 0)


class Things:
    """Remembers the empty table and the things it was shown."""

    def __init__(self, paper: bool = False) -> None:
        self.table = PaperTable() if paper else MarkerTable()
        self.on_paper = paper
        self.known: list[Thing] = []
        self.trouble = ""  # why the last ``learn`` failed, for the person
        self._empty: np.ndarray | None = None
        self._last_centres: list[tuple[float, float]] = []

    @property
    def names(self) -> list[str]:
        return [thing.name for thing in self.known]

    def colours(self) -> dict[str, tuple[float, float, float]]:
        return {thing.name: thing.colour for thing in self.known}

    # --- showing it things ------------------------------------------------------------ #

    def remember_empty_table(self, image: np.ndarray) -> bool:
        picture = self.table.remember(image)
        if picture is None:
            return False
        self.known = []
        self._empty = picture.astype(np.float32)
        return True

    def learn(self, image: np.ndarray) -> bool:
        """Remember the one thing that is new. If False, ``trouble`` says why."""
        seen = self.find_table(image)
        if seen.camera is None:
            self.trouble = " ".join(seen.problems)
            return False
        new = []
        for blob in self._blobs(image, seen):
            radius, height, spot = _measure(blob, seen.camera)
            if all(np.hypot(*np.subtract(spot, k.first_spot)) > 0.04 for k in self.known):
                new.append((blob, radius, height, spot))
        if len(new) != 1:
            self.trouble = (
                f"I see {len(new)} new things. One at a time, please."
                if new
                else "I cannot tell that from the table. Try something with another colour."
            )
            return False
        return self._add(*new[0])

    def meet(self, image: np.ndarray, count: int) -> bool:
        """Get to know everything on the paper at once. If False, ``trouble`` says why.

        This needs no photograph of the empty table: on white paper, whatever is not
        white (or in the shade) is a thing.
        """
        self.known = []
        if self.table.remember(image) is None:
            self.trouble = "I cannot find the paper."
            return False
        seen = self.find_table(image)
        blobs = sorted(self._blobs(image, seen), key=lambda blob: blob.centre[0])
        if len(blobs) != count:
            self.trouble = f"I see {len(blobs)} things on the paper. I need {count}, not touching."
            return False
        for blob in blobs:
            if not self._add(blob, *_measure(blob, seen.camera)):
                self.known = []
                return False
        return True

    def _add(self, blob: Blob, radius: float, height: float, spot: Spot) -> bool:
        looks = Looks.of(blob.pixels)
        alike = [k.name for k in self.known if looks.unlike(k.looks) < TOO_ALIKE]
        if alike:
            self.trouble = f"That looks too much like the {alike[0]} thing. Try something else."
            return False
        typical = np.median(blob.pixels, axis=0)
        name = base = colour_name(typical)
        number = 2
        while name in self.names:
            name, number = f"{base} {number}", number + 1
        red, green, blue = (float(c) / 255 for c in typical[::-1])
        self.known.append(Thing(name, looks, (red, green, blue), radius, height, spot))
        self.trouble = ""
        return True

    # --- finding them again -------------------------------------------------------------- #

    def see_anything(self, image: np.ndarray) -> Observation:
        """Where things are, without saying which is which. Used while learning them."""
        seen = self.find_table(image)
        if seen.camera is not None:
            for number, blob in enumerate(self._same_order(self._blobs(image, seen)), 1):
                seen.layout[f"thing {number}"] = seen.camera.to_table(blob.centre, 0.02)
                seen.outlines[f"thing {number}"] = blob.outline
        return seen

    def _same_order(self, blobs: list[Blob]) -> list[Blob]:
        """Number things as in the last picture, or it would look as if they swap places."""
        last = self._last_centres
        blobs = sorted(blobs, key=lambda blob: blob.centre[0])
        if len(blobs) == len(last) <= 5:
            blobs = min(
                (list(order) for order in permutations(blobs)),
                key=lambda order: sum(
                    np.hypot(*np.subtract(blob.centre, old))
                    for blob, old in zip(order, last, strict=True)
                ),
            )
        self._last_centres = [blob.centre for blob in blobs]
        return blobs

    def see(self, image: np.ndarray) -> Observation:
        """Like ``observe``, but for the things we were shown."""
        seen = self.find_table(image)
        if seen.camera is None:
            return seen
        blobs = self._blobs(image, seen)
        looks = [Looks.of(blob.pixels) for blob in blobs]
        # One row per thing. The extra columns stand for "it is not there".
        costs = np.full((len(self.known), len(blobs) + len(self.known)), STRANGER)
        for i, thing in enumerate(self.known):
            for j, look in enumerate(looks):
                costs[i, j] = thing.looks.unlike(look)
        rows = range(len(self.known))
        best = min(
            permutations(range(costs.shape[1]), len(self.known)),
            key=lambda chosen: sum(costs[i, j] for i, j in zip(rows, chosen, strict=True)),
        )
        for i, j in zip(rows, best, strict=True):
            thing = self.known[i]
            if j >= len(blobs):
                seen.problems.append(
                    f"I cannot see the {thing.name} thing. Leave a gap between them."
                )
                continue
            seen.outlines[thing.name] = blobs[j].outline
            seen.layout[thing.name] = self._stands_at(thing, blobs[j], seen)
        return seen

    def _stands_at(self, thing: Thing, blob: Blob, seen: Observation) -> Spot:
        """Where on the table it stands.

        At the far edge of the paper we only see the lower part of a thing, as its top
        sticks out over the edge. So we ask: standing where would it show this part?
        """
        assert seen.camera is not None
        spot = target = seen.camera.to_table(blob.centre, thing.height / 2)
        for _ in range(4 if self.on_paper else 0):  # each round comes closer
            outline = _outline(spot, thing.radius, thing.height, seen.camera)
            size, part = cv2.intersectConvexConvex(outline, _paper_area(seen))
            if size <= 0:
                return target
            middle = cv2.moments(part)
            centre = (middle["m10"] / middle["m00"], middle["m01"] / middle["m00"])
            off = np.subtract(target, seen.camera.to_table(centre, thing.height / 2))
            spot = (float(spot[0] + off[0]), float(spot[1] + off[1]))
        return spot

    def find_table(self, image: np.ndarray) -> Observation:
        """Where the table and the camera are, but nothing on the table."""
        return self.table.find(image)

    def _blobs(self, image: np.ndarray, seen: Observation) -> list[Blob]:
        assert seen.camera is not None
        if self.on_paper:  # nothing is known about the table or the person around it
            area = np.zeros(image.shape[:2], np.uint8)
            cv2.fillConvexPoly(area, _paper_area(seen).round().astype(np.int32), 255)
        else:
            area = work_area_mask(seen.camera, image.shape[:2])
        left, top, width, height = cv2.boundingRect(area)
        part = np.s_[top : top + height, left : left + width]  # skip the rest of the room
        now = self.table.tidy(image, seen)[part].astype(np.float32)
        if self.table.white is not None:
            empty = np.full_like(now, self.table.white)
        else:
            assert self._empty is not None
            empty = self._empty[part]
        different = np.abs(now - empty).max(axis=2) > DIFFERENT
        share = now / np.maximum(empty, 1.0)
        brightness = share.mean(axis=2)
        shadow = (
            (brightness > DARKEST_SHADOW)
            & (brightness < self.table.brightest_light)
            & (np.ptp(share, axis=2) < SHADOW_TINT * brightness)
        )
        mask = (different & ~shadow & (area[part] > 0)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

        blobs = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            hull = cv2.convexHull(contour + np.array([left, top], np.int32))
            moments = cv2.moments(hull)
            if moments["m00"] <= 0:
                continue
            x, y, wide, high = cv2.boundingRect(hull)
            if x < 2 or x + wide > image.shape[1] - 2 or y + high > image.shape[0] - 2:
                continue  # half out of view: often a strip of table in front of the paper
            centre = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
            spot = seen.camera.to_table(centre)
            small = _outline(spot, RADII[0], 0.0, seen.camera)
            large = _outline(spot, RADII[1], 2 * RADII[1], seen.camera)
            if not cv2.contourArea(small) <= moments["m00"] <= cv2.contourArea(large):
                continue
            inside = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(inside, [contour], -1, 1, -1)
            inside = cv2.erode(inside, np.ones((3, 3), np.uint8))  # edges mix with the table
            pixels = now[(inside & mask) > 0]
            blobs.append(Blob(hull, centre, self._as_if_well_lit(pixels, inside, mask, now, empty)))
        return [blob for blob in blobs if len(blob.pixels) >= 20]

    def _as_if_well_lit(
        self,
        pixels: np.ndarray,
        inside: np.ndarray,
        mask: np.ndarray,
        now: np.ndarray,
        empty: np.ndarray,
    ) -> np.ndarray:
        """A red cap in the shade must look like the same cap in the light.

        The table right around a thing shows how much light falls there.
        """
        around = cv2.dilate(inside, np.ones((25, 25), np.uint8)) > 0
        around &= cv2.dilate(mask, np.ones((7, 7), np.uint8)) == 0
        if around.sum() < 50 or len(pixels) == 0:
            return pixels
        light = np.median(now[around], axis=0)
        normal = np.median(empty[around], axis=0) if self.table.white is None else self.table.white
        return np.clip(pixels * (normal / np.maximum(light, 1)), 0, 255)


def _paper_area(seen: Observation) -> np.ndarray:
    """The paper in the picture, without its outermost pixels."""
    assert seen.camera is not None and seen.frame is not None
    corners = seen.camera.to_pixels([(*spot, 0.0) for spot in seen.frame.values()])
    middle = corners.mean(axis=0)
    inward = middle - corners
    inward /= np.linalg.norm(inward, axis=1)[:, None]
    return (corners + EDGE * inward).astype(np.float32)


def _outline(spot: Spot, radius: float, height: float, camera: Camera) -> np.ndarray:
    """The pixels a round thing standing at ``spot`` would cover."""
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    x, y = spot
    ring = [(x + radius * np.cos(a), y + radius * np.sin(a)) for a in angles]
    points = camera.to_pixels([(px, py, z) for px, py in ring for z in (0.0, height)])
    return cv2.convexHull(points.astype(np.float32))


def _measure(blob: Blob, camera: Camera) -> tuple[float, float, Spot]:
    """How wide and tall a thing is, and where it stands.

    Its height matters: a tall thing's middle is far above the table, and following the
    line of sight down to the table would land behind it. We try many sizes and keep the
    one whose outline covers the blob best.
    """
    left, top, width, height_px = cv2.boundingRect(blob.outline)
    pad = 20
    offset = np.array([left - pad, top - pad], np.float32)
    size = (height_px + 2 * pad, width + 2 * pad)

    def filled(outline: np.ndarray) -> np.ndarray:
        mask = np.zeros(size, np.uint8)
        moved = outline.reshape(-1, 2).astype(np.float32) - offset
        cv2.fillConvexPoly(mask, moved.round().astype(np.int32), 1)
        return mask > 0

    real = filled(blob.outline)
    best = (-1.0, RADII[0], 0.0, (0.0, 0.0))
    for height in np.arange(0.0, 0.121, 0.01):
        spot = camera.to_table(blob.centre, height / 2)
        for radius in np.arange(RADII[0], RADII[1] + 0.001, 0.003):
            guess = filled(_outline(spot, float(radius), float(height), camera))
            overlap = float((real & guess).sum() / (real | guess).sum())
            if overlap > best[0] + 1e-3:  # when equal, the lower guess wins
                best = (overlap, float(radius), float(height), spot)
    return best[1], best[2], best[3]
