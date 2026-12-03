"""Compose a finished picture: background, glyph grid, glow and HUD.

Used by both the desktop window and the browser stream, so they look the same.
"""

from __future__ import annotations

import numpy as np
import pygame

from . import glyphs as g
from .scene import CENTER, HEIGHT, HORIZON_Y, WIDTH, Scene

COMMANDS: tuple[tuple[str, str, str], ...] = (
    # command, button label, key hint
    ("breach", "BREACH", "SPACE"),
    ("spout", "SPOUT", "S"),
    ("mode", "SWIM / SPIN", "M"),
    ("style", "GLYPHS", "G"),
    ("theme", "THEME", "T"),
    ("density", "DETAIL", "D"),
    ("bloom", "GLOW", "B"),
    ("pause", "PAUSE", "P"),
    ("reset", "RESET", "R"),
)


def _glow_weights() -> np.ndarray:
    """How strongly each glyph radiates."""
    weight = np.zeros(32, dtype=np.float32)
    weight[g.RAMP_FIRST:g.RAMP_FIRST + g.RAMP_COUNT] = np.linspace(0.10, 0.34, g.RAMP_COUNT)
    weight[[g.EDGE_H, g.EDGE_BACK, g.EDGE_V, g.EDGE_FWD]] = 0.42
    weight[[g.WATER_LOW, g.WATER_MID, g.WATER_CREST]] = (0.05, 0.12, 0.24)
    weight[[g.DROP, g.BUBBLE, g.SPARK, g.EYE, g.DOT]] = (0.38, 0.20, 0.34, 0.75, 0.04)
    return weight


GLOW_WEIGHT = _glow_weights()


def font(size: int, bold: bool = True) -> pygame.font.Font:
    return pygame.font.SysFont("bahnschrift,dejavusans,arial", size, bold=bold)


class Renderer:
    def __init__(self, scene: Scene) -> None:
        pygame.font.init()
        self.scene = scene
        self.style_index = 0
        self.theme_index = 0
        self.bloom = True
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self._atlases: dict[tuple[int, str, str], g.Atlas] = {}
        self._backgrounds: dict[str, pygame.Surface] = {}
        self._title = font(38)
        self._small = font(14)
        self._button = font(15)
        self._key = font(11, bold=False)
        self.button_rects: list[tuple[pygame.Rect, str]] = []
        self._layout_buttons()

    @property
    def theme(self) -> g.Theme:
        return g.THEMES[self.theme_index]

    @property
    def style(self) -> str:
        return g.STYLES[self.style_index]

    def command(self, name: str) -> bool:
        """Apply a control by name. Returns False for unknown commands."""
        scene = self.scene
        actions = {
            "breach": scene.breach,
            "spout": scene.spout,
            "mode": scene.toggle_mode,
            "style": lambda: setattr(self, "style_index", (self.style_index + 1) % len(g.STYLES)),
            "theme": lambda: setattr(self, "theme_index", (self.theme_index + 1) % len(g.THEMES)),
            "density": lambda: scene.set_density(scene.density + 1),
            "bloom": lambda: setattr(self, "bloom", not self.bloom),
            "pause": lambda: setattr(scene, "paused", not scene.paused),
            "reset": scene.reset_view,
            "left": lambda: scene.rotate(-0.26, 0.0),
            "right": lambda: scene.rotate(0.26, 0.0),
            "up": lambda: scene.rotate(0.0, -0.18),
            "down": lambda: scene.rotate(0.0, 0.18),
            "zoom_in": lambda: scene.zoom_by(1.1),
            "zoom_out": lambda: scene.zoom_by(1 / 1.1),
        }
        action = actions.get(name)
        if action is None:
            return False
        action()
        return True

    # ---- pieces -------------------------------------------------------------
    def _atlas(self) -> g.Atlas:
        key = (self.scene.cell, self.style, self.theme.name)
        atlas = self._atlases.get(key)
        if atlas is None:
            atlas = self._atlases[key] = g.Atlas(self.scene.cell, self.style, self.theme)
        return atlas

    def _background(self) -> pygame.Surface:
        theme = self.theme
        cached = self._backgrounds.get(theme.name)
        if cached is not None:
            return cached
        y = np.arange(HEIGHT, dtype=np.float32)[None, :]
        x = np.arange(WIDTH, dtype=np.float32)[:, None]
        k = np.clip(y / HEIGHT, 0, 1)[..., None]
        top = np.array(theme.sky_top, dtype=np.float32)
        bottom = np.array(theme.sky_bottom, dtype=np.float32)
        image = np.broadcast_to(top + (bottom - top) * k, (WIDTH, HEIGHT, 3)).copy()

        glow = np.array(theme.glow, dtype=np.float32)
        halo = np.exp(-(((x - CENTER[0]) / 390) ** 2 + ((y - CENTER[1]) / 300) ** 2))
        image += halo[..., None] * glow * 0.20
        horizon = np.exp(-(((y - HORIZON_Y) / 26) ** 2)) * np.exp(-(((x - WIDTH / 2) / 520) ** 2))
        image += horizon[..., None] * glow * 0.30
        # light shafts falling from above
        for center, width, strength in ((300, 42, 0.07), (520, 18, 0.05), (900, 60, 0.06), (1060, 22, 0.04)):
            shaft = np.exp(-(((x + y * 0.34 - center - 90) / width) ** 2))
            image += (shaft * np.clip(1 - y / HORIZON_Y, 0, 1))[..., None] * glow * strength * 2.2
        surface = pygame.surfarray.make_surface(np.clip(image, 0, 255).astype(np.uint8))
        self._backgrounds[theme.name] = surface
        return surface

    def _layout_buttons(self) -> None:
        widths = [max(86, self._button.size(label)[0] + 30) for _, label, _ in COMMANDS]
        gap = 8
        x = (WIDTH - sum(widths) - gap * (len(widths) - 1)) // 2
        self.button_rects = []
        for (name, _, _), w in zip(COMMANDS, widths):
            self.button_rects.append((pygame.Rect(x, HEIGHT - 52, w, 42), name))
            x += w + gap

    def _draw_title(self) -> None:
        accent = self.theme.body[1]
        pygame.draw.rect(self.canvas, accent, pygame.Rect(28, 26, 6, 58))
        self.canvas.blit(self._title.render("ABYSS", True, (240, 246, 255)), (46, 20))
        info = (f"{self.scene.mode}   {self.style}   {self.theme.name}"
                + ("   PAUSED" if self.scene.paused else ""))
        self.canvas.blit(self._small.render(info, True, self.theme.body[2]), (48, 66))

    def _draw_buttons(self, hover: tuple[int, int] | None, fps: float | None) -> None:
        accent = self.theme.body[1]
        for (rect, _), (_, label, key) in zip(self.button_rects, COMMANDS):
            hot = hover is not None and rect.collidepoint(hover)
            panel = pygame.Surface(rect.size, pygame.SRCALPHA)
            panel.fill((*accent, 235) if hot else (6, 10, 26, 215))
            self.canvas.blit(panel, rect.topleft)
            pygame.draw.rect(self.canvas, accent, rect, 2)
            text = self._button.render(label, True, (255, 255, 255))
            self.canvas.blit(text, text.get_rect(midtop=(rect.centerx, rect.top + 6)))
            hint = self._key.render(key, True, (190, 204, 240))
            self.canvas.blit(hint, hint.get_rect(midbottom=(rect.centerx, rect.bottom - 3)))
        tip = "drag to rotate  /  scroll to zoom  /  H hide controls  /  F fullscreen"
        text = self._key.render(tip, True, self.theme.body[2])
        self.canvas.blit(text, text.get_rect(topright=(WIDTH - 24, 28)))
        if fps is not None:
            meter = self._key.render(f"{fps:.0f} FPS", True, self.theme.body[2])
            self.canvas.blit(meter, meter.get_rect(topright=(WIDTH - 24, 46)))

    def _apply_bloom(self, glyph: np.ndarray, color: np.ndarray) -> None:
        """Neon glow, built from the glyph grid so it never reads back the screen."""
        atlas = self._atlas()
        palette = np.array(atlas.colors, dtype=np.float32)
        light = palette[color] * GLOW_WEIGHT[glyph][..., None]
        small = pygame.surfarray.make_surface(light.swapaxes(0, 1).astype(np.uint8))
        rows, cols = glyph.shape
        cell = self.scene.cell
        soft = pygame.transform.smoothscale(small, (cols // 2, rows // 2))
        half = pygame.transform.smoothscale(soft, (cols * cell // 2, rows * cell // 2))
        glow = pygame.transform.scale(half, (cols * cell, rows * cell))
        self.canvas.blit(glow, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    # ---- public -------------------------------------------------------------
    def draw(self, hud: bool = True, buttons: bool = True,
             hover: tuple[int, int] | None = None, fps: float | None = None) -> pygame.Surface:
        glyph, color = self.scene.frame()
        atlas = self._atlas()
        cell = self.scene.cell
        self.canvas.blit(self._background(), (0, 0))

        rows, cols = np.nonzero(glyph)
        keys = glyph[rows, cols].astype(np.int32) * 256 + color[rows, cols]
        get = atlas.get
        self.canvas.blits(
            [(get(k), (x, y)) for k, x, y in zip(keys.tolist(), (cols * cell).tolist(),
                                                  (rows * cell).tolist())],
            doreturn=False)

        if self.bloom:
            self._apply_bloom(glyph, color)
        if hud:
            self._draw_title()
            if buttons:
                self._draw_buttons(hover, fps)
        return self.canvas
