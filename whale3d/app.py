"""The desktop window and the launch chooser."""

from __future__ import annotations

import math
import sys

import pygame

from .icon import whale_icon
from .render import Renderer, font
from .scene import HEIGHT, WIDTH, Scene

FPS_CAP = 60

KEYS: dict[int, str] = {
    pygame.K_SPACE: "breach",
    pygame.K_s: "spout",
    pygame.K_m: "mode",
    pygame.K_g: "style",
    pygame.K_t: "theme",
    pygame.K_d: "density",
    pygame.K_b: "bloom",
    pygame.K_p: "pause",
    pygame.K_r: "reset",
    pygame.K_LEFT: "left",
    pygame.K_RIGHT: "right",
    pygame.K_UP: "up",
    pygame.K_DOWN: "down",
    pygame.K_EQUALS: "zoom_in",
    pygame.K_PLUS: "zoom_in",
    pygame.K_MINUS: "zoom_out",
}


class Window:
    """A resizable window that letterboxes the fixed-size canvas."""

    def __init__(self, title: str = "ABYSS - 3D glyph whale") -> None:
        if sys.platform == "win32":
            # Keep Windows display scaling from blurring the glyphs.
            import ctypes
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass
        pygame.init()
        icon = whale_icon(size=64)
        pygame.display.set_icon(pygame.image.frombuffer(icon.tobytes(), icon.size, "RGBA"))
        desktop_w, desktop_h = pygame.display.get_desktop_sizes()[0]
        fit = min(1.0, desktop_w * 0.94 / WIDTH, desktop_h * 0.88 / HEIGHT)
        self.windowed_size = (int(WIDTH * fit), int(HEIGHT * fit))
        self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
        pygame.display.set_caption(title)
        self.fullscreen = False
        self._viewport = pygame.Rect(0, 0, *self.windowed_size)

    def toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)

    def to_canvas(self, pos: tuple[int, int]) -> tuple[int, int]:
        v = self._viewport
        return (int((pos[0] - v.x) * WIDTH / max(1, v.width)),
                int((pos[1] - v.y) * HEIGHT / max(1, v.height)))

    def present(self, canvas: pygame.Surface) -> None:
        self.screen = pygame.display.get_surface()
        sw, sh = self.screen.get_size()
        scale = min(sw / WIDTH, sh / HEIGHT)
        size = (max(1, round(WIDTH * scale)), max(1, round(HEIGHT * scale)))
        self._viewport = pygame.Rect((sw - size[0]) // 2, (sh - size[1]) // 2, *size)
        self.screen.fill((0, 0, 0))
        if size == (WIDTH, HEIGHT):
            self.screen.blit(canvas, self._viewport)
        else:
            self.screen.blit(pygame.transform.smoothscale(canvas, size), self._viewport)
        pygame.display.flip()


def choose(window: Window, renderer: Renderer) -> str | None:
    """Let the person pick. Returns "app", "web" or None if they closed it."""
    clock = pygame.time.Clock()
    cards = {
        "app": pygame.Rect(250, 662, 370, 120),
        "web": pygame.Rect(660, 662, 370, 120),
    }
    text = {
        "app": ("DESKTOP APP", "Opens here in this window", "press 1"),
        "web": ("BROWSER", "Runs locally, opens in your browser", "press 2"),
    }
    title_font, card_font, small_font = font(30), font(32), font(16, bold=False)
    elapsed = 0.0
    while True:
        dt = clock.tick(FPS_CAP) / 1000.0
        elapsed += dt
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key in (pygame.K_1, pygame.K_KP1, pygame.K_RETURN):
                    return "app"
                if event.key in (pygame.K_2, pygame.K_KP2):
                    return "web"
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = window.to_canvas(event.pos)
                for name, rect in cards.items():
                    if rect.collidepoint(pos):
                        return name

        renderer.scene.update(dt)
        canvas = renderer.draw(hud=False)
        accent = renderer.theme.body[1]
        prompt = title_font.render("HOW DO YOU WANT TO RUN IT?", True, (240, 246, 255))
        canvas.blit(prompt, prompt.get_rect(center=(WIDTH // 2, 638)))
        pos = window.to_canvas(pygame.mouse.get_pos())
        pulse = 0.5 + 0.5 * math.sin(elapsed * 3)
        for name, rect in cards.items():
            hot = rect.collidepoint(pos)
            panel = pygame.Surface(rect.size, pygame.SRCALPHA)
            panel.fill((*accent, 235) if hot else (5, 9, 24, 228))
            canvas.blit(panel, rect.topleft)
            pygame.draw.rect(canvas, accent, rect, 4 if hot else 2 + int(pulse * 1.5))
            head, sub, key = text[name]
            for line, face, y, tint in (
                (head, card_font, rect.top + 38, (255, 255, 255)),
                (sub, small_font, rect.top + 74, (214, 226, 255)),
                (key, small_font, rect.top + 98, (150, 170, 230)),
            ):
                surf = face.render(line, True, tint)
                canvas.blit(surf, surf.get_rect(center=(rect.centerx, y)))
        window.present(canvas)


def run_app(window: Window | None = None, renderer: Renderer | None = None,
            max_seconds: float | None = None) -> None:
    window = window or Window()
    renderer = renderer or Renderer(Scene())
    scene = renderer.scene
    clock = pygame.time.Clock()
    hud = True
    dragging = False
    elapsed = 0.0
    running = True
    while running:
        dt = clock.tick(FPS_CAP) / 1000.0
        elapsed += dt
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if window.fullscreen:
                        window.toggle_fullscreen()
                    else:
                        running = False
                elif event.key == pygame.K_h:
                    hud = not hud
                elif event.key == pygame.K_f:
                    window.toggle_fullscreen()
                elif event.key in KEYS:
                    renderer.command(KEYS[event.key])
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = window.to_canvas(event.pos)
                hit = next((name for rect, name in renderer.button_rects
                            if hud and rect.collidepoint(pos)), None)
                if hit:
                    renderer.command(hit)
                else:
                    dragging = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                scene.rotate(event.rel[0] * 0.008, event.rel[1] * 0.006)
            elif event.type == pygame.MOUSEWHEEL:
                scene.zoom_by(1.08 ** event.y)

        scene.update(dt)
        hover = window.to_canvas(pygame.mouse.get_pos())
        window.present(renderer.draw(hud=hud, hover=hover, fps=clock.get_fps()))
        if max_seconds is not None and elapsed >= max_seconds:
            running = False
    pygame.quit()
