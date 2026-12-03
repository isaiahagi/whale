"""Hand-drawn glyphs and colour themes.

No system fonts and no letters or digits: every glyph is a shape drawn here,
so it looks identical on every machine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pygame

# ---- glyph ids -------------------------------------------------------------
EMPTY = 0
RAMP_FIRST = 1
RAMP_COUNT = 8
EDGE_H, EDGE_BACK, EDGE_V, EDGE_FWD = 9, 10, 11, 12
WATER_LOW, WATER_MID, WATER_CREST = 13, 14, 15
DROP, BUBBLE, SPARK, EYE, DOT = 16, 17, 18, 19, 20

# ---- colour ids ------------------------------------------------------------
BODY_FIRST, BODY_COUNT = 0, 32
WATER_FIRST, WATER_COUNT = 32, 16
FOAM, SPRAY, EYE_COLOR = 48, 49, 50
PLANKTON_FIRST, PLANKTON_COUNT = 51, 5
COLOR_COUNT = PLANKTON_FIRST + PLANKTON_COUNT

STYLES = ("VOXEL", "BLADE", "ORB")

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Theme:
    name: str
    body: tuple[RGB, RGB, RGB, RGB]  # shadow, base, light, highlight
    water: tuple[RGB, RGB, RGB]      # deep, mid, crest
    sky_top: RGB
    sky_bottom: RGB
    glow: RGB


THEMES: tuple[Theme, ...] = (
    Theme("DEEPSEEK",
          ((20, 32, 110), (77, 107, 254), (128, 170, 255), (232, 244, 255)),
          ((12, 30, 84), (32, 88, 190), (120, 215, 255)),
          (3, 5, 16), (7, 14, 42), (40, 70, 200)),
    Theme("INFERNO",
          ((92, 10, 20), (240, 62, 36), (255, 158, 40), (255, 244, 200)),
          ((60, 8, 26), (150, 30, 40), (255, 150, 70)),
          (10, 3, 6), (36, 8, 14), (190, 50, 30)),
    Theme("TOXIC",
          ((6, 62, 44), (20, 214, 120), (150, 255, 110), (240, 255, 220)),
          ((4, 40, 40), (12, 108, 96), (110, 255, 200)),
          (2, 9, 8), (4, 26, 22), (20, 150, 90)),
    Theme("GHOST",
          ((52, 58, 76), (160, 172, 200), (214, 224, 244), (255, 255, 255)),
          ((26, 30, 44), (76, 86, 112), (200, 214, 240)),
          (4, 4, 7), (16, 18, 26), (90, 100, 140)),
)


def _lerp_stops(stops: list[tuple[float, RGB]], t: float) -> RGB:
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            k = 0.0 if t1 == t0 else max(0.0, (t - t0) / (t1 - t0))
            return tuple(int(round(a + (b - a) * k)) for a, b in zip(c0, c1))  # type: ignore[return-value]
    return stops[-1][1]


def palette(theme: Theme) -> list[RGB]:
    colors: list[RGB] = [(0, 0, 0)] * COLOR_COUNT
    shadow, base, light, high = theme.body
    body_stops = [(0.0, shadow), (0.5, base), (0.78, light), (1.0, high)]
    for i in range(BODY_COUNT):
        colors[BODY_FIRST + i] = _lerp_stops(body_stops, i / (BODY_COUNT - 1))
    deep, mid, crest = theme.water
    water_stops = [(0.0, deep), (0.6, mid), (1.0, crest)]
    for i in range(WATER_COUNT):
        colors[WATER_FIRST + i] = _lerp_stops(water_stops, i / (WATER_COUNT - 1))
    colors[FOAM] = high
    colors[SPRAY] = light
    colors[EYE_COLOR] = (255, 255, 255)
    for i in range(PLANKTON_COUNT):
        k = 0.25 + 0.75 * i / (PLANKTON_COUNT - 1)
        colors[PLANKTON_FIRST + i] = tuple(  # type: ignore[assignment]
            int(a + (b - a) * k) for a, b in zip(theme.sky_bottom, light)
        )
    return colors


# ---- drawing ---------------------------------------------------------------

def _shade(color: RGB, factor: float) -> RGB:
    if factor >= 1.0:
        k = factor - 1.0
        return tuple(int(c + (255 - c) * k) for c in color)  # type: ignore[return-value]
    return tuple(int(c * factor) for c in color)  # type: ignore[return-value]


def _line(surf: pygame.Surface, color: RGB, a: tuple[float, float],
          b: tuple[float, float], width: float) -> None:
    """Thick line with round caps. Coordinates are fractions of the cell."""
    size = surf.get_width()
    p0 = np.array(a) * size
    p1 = np.array(b) * size
    w = width * size
    d = p1 - p0
    n = np.array([-d[1], d[0]])
    n = n / (np.linalg.norm(n) or 1.0) * (w / 2)
    pygame.draw.polygon(surf, color, [p0 + n, p1 + n, p1 - n, p0 - n])
    pygame.draw.circle(surf, color, p0, w / 2)
    pygame.draw.circle(surf, color, p1, w / 2)


def _voxel(surf: pygame.Surface, color: RGB, extent: float) -> None:
    """A little extruded cube: lit top, shaded right side."""
    s = surf.get_width()
    side = extent * s
    depth = side * 0.22
    x0 = (s - side) / 2
    y0 = (s - side) / 2
    face = side - depth
    top = [(x0, y0 + depth), (x0 + depth, y0), (x0 + side, y0), (x0 + face, y0 + depth)]
    right = [(x0 + face, y0 + depth), (x0 + side, y0), (x0 + side, y0 + face), (x0 + face, y0 + side)]
    pygame.draw.polygon(surf, _shade(color, 1.35), top)
    pygame.draw.polygon(surf, _shade(color, 0.48), right)
    pygame.draw.rect(surf, color, pygame.Rect(x0, y0 + depth, face + 1, face + 1))


def _blade(surf: pygame.Surface, color: RGB, level: int) -> None:
    """Sharp strokes that get heavier as the surface gets brighter."""
    s = surf.get_width()
    c = s / 2
    if level == 0:
        _line(surf, color, (0.38, 0.62), (0.62, 0.38), 0.18)
    elif level == 1:
        _line(surf, color, (0.24, 0.76), (0.76, 0.24), 0.2)
    elif level == 2:
        _line(surf, color, (0.18, 0.62), (0.62, 0.18), 0.17)
        _line(surf, color, (0.40, 0.82), (0.82, 0.40), 0.17)
    elif level == 3:
        _line(surf, color, (0.5, 0.14), (0.5, 0.86), 0.2)
        _line(surf, color, (0.14, 0.5), (0.86, 0.5), 0.2)
    elif level == 4:
        _line(surf, color, (0.2, 0.2), (0.8, 0.8), 0.24)
        _line(surf, color, (0.2, 0.8), (0.8, 0.2), 0.24)
    elif level == 5:
        pts = []
        for i in range(8):
            angle = i * np.pi / 4
            r = s * (0.5 if i % 2 == 0 else 0.2)
            pts.append((c + np.cos(angle) * r, c + np.sin(angle) * r))
        pygame.draw.polygon(surf, color, pts)
        pygame.draw.circle(surf, color, (c, c), s * 0.24)
    elif level == 6:
        pygame.draw.polygon(surf, color, [(c, s * 0.03), (s * 0.97, c), (c, s * 0.97), (s * 0.03, c)])
    else:
        k = s * 0.24
        lo, hi = s * 0.07, s * 0.93
        pygame.draw.polygon(surf, color, [
            (lo + k, lo), (hi, lo), (hi, hi - k), (hi - k, hi), (lo, hi), (lo, lo + k)])
        _line(surf, _shade(color, 1.45), (0.27, 0.44), (0.44, 0.27), 0.11)


def _orb(surf: pygame.Surface, color: RGB, radius: float) -> None:
    s = surf.get_width()
    c = s / 2
    pygame.draw.circle(surf, _shade(color, 0.6), (c, c), radius * s)
    pygame.draw.circle(surf, color, (c - s * 0.03, c - s * 0.03), radius * s * 0.84)
    pygame.draw.circle(surf, _shade(color, 1.5), (c - radius * s * 0.34, c - radius * s * 0.34),
                       radius * s * 0.24)


def draw_glyph(surf: pygame.Surface, glyph: int, color: RGB, style: str) -> None:
    """Paint one glyph onto a square, transparent surface."""
    s = surf.get_width()
    c = s / 2
    if RAMP_FIRST <= glyph < RAMP_FIRST + RAMP_COUNT:
        level = glyph - RAMP_FIRST
        k = level / (RAMP_COUNT - 1)
        if style == "VOXEL":
            _voxel(surf, color, 0.52 + 0.38 * k)
        elif style == "BLADE":
            _blade(surf, color, level)
        else:
            _orb(surf, color, 0.24 + 0.22 * k)
    elif glyph == EDGE_H:
        _line(surf, color, (0.05, 0.5), (0.95, 0.5), 0.3)
    elif glyph == EDGE_V:
        _line(surf, color, (0.5, 0.05), (0.5, 0.95), 0.3)
    elif glyph == EDGE_BACK:
        _line(surf, color, (0.1, 0.1), (0.9, 0.9), 0.3)
    elif glyph == EDGE_FWD:
        _line(surf, color, (0.1, 0.9), (0.9, 0.1), 0.3)
    elif glyph == WATER_LOW:
        _line(surf, color, (0.2, 0.6), (0.8, 0.6), 0.14)
    elif glyph == WATER_MID:
        _line(surf, color, (0.1, 0.62), (0.5, 0.4), 0.17)
        _line(surf, color, (0.5, 0.4), (0.9, 0.62), 0.17)
    elif glyph == WATER_CREST:
        _line(surf, color, (0.08, 0.68), (0.5, 0.28), 0.24)
        _line(surf, color, (0.5, 0.28), (0.92, 0.68), 0.24)
    elif glyph == DROP:
        pygame.draw.circle(surf, color, (c, s * 0.62), s * 0.27)
        pygame.draw.polygon(surf, color, [(c, s * 0.06), (s * 0.24, s * 0.58), (s * 0.76, s * 0.58)])
    elif glyph == BUBBLE:
        pygame.draw.circle(surf, color, (c, c), s * 0.42, max(1, int(s * 0.13)))
        pygame.draw.circle(surf, _shade(color, 1.6), (s * 0.36, s * 0.36), s * 0.09)
    elif glyph == SPARK:
        pygame.draw.polygon(surf, color, [
            (c, 0), (s * 0.62, s * 0.38), (s, c), (s * 0.62, s * 0.62),
            (c, s), (s * 0.38, s * 0.62), (0, c), (s * 0.38, s * 0.38)])
    elif glyph == EYE:
        pygame.draw.rect(surf, color, pygame.Rect(s * 0.03, s * 0.03, s * 0.94, s * 0.94),
                         border_radius=int(s * 0.28))
    elif glyph == DOT:
        pygame.draw.circle(surf, color, (c, c), s * 0.13)


class Atlas:
    """Lazily rendered, anti-aliased glyph sprites for one style/theme/size."""

    SUPERSAMPLE = 4

    def __init__(self, cell: int, style: str, theme: Theme) -> None:
        self.cell = cell
        self.style = style
        self.colors = palette(theme)
        self._cache: dict[int, pygame.Surface] = {}

    def get(self, key: int) -> pygame.Surface:
        """`key` is glyph_id * 256 + color_id."""
        sprite = self._cache.get(key)
        if sprite is None:
            glyph, color_id = divmod(key, 256)
            color = self.colors[color_id]
            big = pygame.Surface((self.cell * self.SUPERSAMPLE,) * 2, pygame.SRCALPHA)
            big.fill((*color, 0))
            draw_glyph(big, glyph, color, self.style)
            sprite = pygame.transform.smoothscale(big, (self.cell, self.cell))
            if pygame.display.get_init() and pygame.display.get_surface() is not None:
                sprite = sprite.convert_alpha()  # match the window for faster blits
            self._cache[key] = sprite
        return sprite
