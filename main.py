"""ABYSS - a 3D glyph-art whale.

    python main.py             choose desktop app or browser
    python main.py --app       desktop window
    python main.py --web       local server, shown in your browser
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

try:
    import numpy  # noqa: F401
    import PIL  # noqa: F401
    import pygame
except ImportError as error:
    sys.exit(f"Missing dependency: {error.name}\nRun:  python -m pip install -r requirements.txt")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ABYSS - 3D glyph-art whale")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--app", action="store_true", help="run as a desktop window")
    mode.add_argument("--web", action="store_true", help="serve it to your browser")
    parser.add_argument("--port", type=int, default=8765, help="browser mode port (default 8765)")
    parser.add_argument("--no-open", action="store_true", help="do not open the browser automatically")
    return parser.parse_args(argv)


def show_loading(screen: pygame.Surface) -> None:
    """Something to look at while the 3D model is built."""
    from whale3d.render import font

    pygame.font.init()
    screen.fill((3, 5, 16))
    text = font(30).render("BUILDING THE WHALE...", True, (143, 176, 255))
    screen.blit(text, text.get_rect(center=screen.get_rect().center))
    pygame.display.flip()
    pygame.event.pump()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.web:
        from whale3d.web import run_web
        run_web(args.port, open_browser=not args.no_open)
        return

    from whale3d.app import Window, choose, run_app
    from whale3d.render import Renderer
    from whale3d.scene import Scene

    window = Window()
    show_loading(window.screen)
    renderer = Renderer(Scene())

    choice = "app" if args.app else choose(window, renderer)
    if choice == "app":
        run_app(window, renderer)
    elif choice == "web":
        mesh = renderer.scene.mesh      # reuse it, so the server starts at once
        pygame.quit()
        from whale3d.web import run_web
        run_web(args.port, open_browser=not args.no_open, mesh=mesh)
    else:
        pygame.quit()


if __name__ == "__main__":
    main()
