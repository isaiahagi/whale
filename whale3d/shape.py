"""The whale's 2D outline, hand-shaped to evoke the DeepSeek whale mark.

Coordinates are authored on a roughly 720 x 720 drawing board (y down), then
converted to model space: x right, y up, the whale spanning about -1..1.

Each contour is a list of *runs*. A run is smoothed with a Catmull-Rom spline;
where one run ends and the next begins you get a sharp corner.
"""

from __future__ import annotations

import numpy as np

Point = tuple[float, float]
Run = list[Point]

BOARD_CENTER: Point = (359.0, 354.0)
BOARD_SCALE: float = 359.0

OUTLINE: list[Run] = [
    # round back of the head
    [(0, 335), (10, 265), (40, 205), (85, 160), (145, 130), (205, 122), (262, 127)],
    # dorsal fin
    [(262, 127), (300, 114), (340, 103), (372, 103), (384, 111)],
    # fin trailing edge into the back
    [(384, 111), (367, 123), (358, 142), (361, 162), (374, 175), (410, 203),
     (448, 241), (482, 272), (523, 294)],
    [(523, 294), (530, 290), (537, 262), (534, 256)],
    # tail: left lobe
    [(534, 256), (506, 233), (487, 202), (479, 165), (481, 128), (493, 95),
     (501, 90), (508, 94)],
    [(508, 94), (517, 122), (533, 138), (558, 150), (576, 166), (585, 188)],
    # tail: right lobe
    [(585, 188), (608, 171), (634, 164), (662, 163), (682, 155), (706, 134),
     (715, 134), (718, 145)],
    [(718, 145), (713, 190), (697, 224), (672, 249), (640, 265), (604, 272)],
    # peduncle and belly side
    [(604, 272), (602, 300), (592, 360), (575, 420), (550, 465), (520, 500), (501, 515)],
    # flipper
    [(501, 515), (525, 524), (562, 540), (570, 551), (564, 566), (540, 573),
     (505, 575), (470, 571), (447, 563)],
    # big curl underneath
    [(447, 563), (405, 592), (350, 611), (280, 618), (210, 609), (145, 580),
     (85, 535), (40, 478), (10, 410), (0, 335)],
]

MOUTH: list[Run] = [
    [(48, 296), (58, 281), (90, 279), (135, 287), (185, 305), (235, 335),
     (280, 375), (320, 425), (355, 478), (395, 522), (437, 556)],
    [(437, 556), (400, 558), (370, 553), (345, 540), (300, 505), (260, 480), (238, 474)],
    [(238, 474), (233, 485), (236, 505), (248, 523), (245, 535), (225, 541),
     (200, 537), (180, 527), (140, 498), (100, 450), (72, 395), (55, 340), (48, 296)],
]

EYE_PATCH: list[Run] = [
    [(373, 313), (380, 302), (395, 299), (418, 306), (440, 325), (462, 355),
     (477, 380), (475, 392), (455, 398), (438, 397), (422, 388), (412, 372),
     (412, 345), (409, 332), (398, 324), (382, 323), (373, 319), (373, 313)],
]

EYE_CENTER: Point = (386.0, 347.0)
EYE_RADIUS: float = 9.0
EYE_PATCH_SCALE: float = 1.17

BLOWHOLE: Point = (215.0, 128.0)
MOUTH_TIP: Point = (110.0, 380.0)
TAIL_PIVOT: Point = (566.0, 292.0)


def to_model(points: np.ndarray) -> np.ndarray:
    """Convert drawing-board points (N, 2) into model space."""
    out = np.empty_like(points, dtype=np.float64)
    out[:, 0] = (points[:, 0] - BOARD_CENTER[0]) / BOARD_SCALE
    out[:, 1] = (BOARD_CENTER[1] - points[:, 1]) / BOARD_SCALE
    return out


def point_to_model(point: Point) -> tuple[float, float]:
    x, y = to_model(np.array([point], dtype=np.float64))[0]
    return float(x), float(y)


def _smooth_run(run: Run, steps: int) -> list[np.ndarray]:
    """Catmull-Rom through every point of a run (end point excluded)."""
    pts = np.array(run, dtype=np.float64)
    if len(pts) == 2:
        padded = pts
    else:
        padded = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out: list[np.ndarray] = []
    for i in range(len(pts) - 1):
        if len(pts) == 2:
            p1, p2 = pts[0], pts[1]
            p0, p3 = 2 * p1 - p2, 2 * p2 - p1
        else:
            p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        t = np.linspace(0.0, 1.0, steps, endpoint=False)[:, None]
        t2, t3 = t * t, t * t * t
        seg = 0.5 * (
            2 * p1
            + (p2 - p0) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
            + (3 * p1 - p0 - 3 * p2 + p3) * t3
        )
        out.append(seg)
    return out


def contour(runs: list[Run], steps: int = 5) -> np.ndarray:
    """A closed polygon (N, 2) in model space."""
    pieces: list[np.ndarray] = []
    for run in runs:
        pieces.extend(_smooth_run(run, steps))
    return to_model(np.vstack(pieces))


def all_contours() -> list[np.ndarray]:
    """Outer silhouette followed by the holes. Filled with the even-odd rule."""
    patch = contour(EYE_PATCH)
    centre = (patch.min(axis=0) + patch.max(axis=0)) / 2
    # Slightly oversized so it survives being drawn with coarse glyphs.
    patch = centre + (patch - centre) * EYE_PATCH_SCALE
    return [contour(OUTLINE), contour(MOUTH), patch]
