"""python -m unittest discover -s tests -v"""

from __future__ import annotations

import os
import sys
import threading
import unittest
import urllib.error
import urllib.request

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pygame

from whale3d import glyphs as g
from whale3d import model, shape
from whale3d.app import KEYS, Window, choose, run_app
from whale3d.render import COMMANDS, Renderer
from whale3d.scene import BREACH_SECONDS, DENSITIES, INTRO_SECONDS, Scene
from whale3d.web import create_server

MESH = model.build()


def advance(scene: Scene, seconds: float) -> None:
    for _ in range(int(seconds * 30)):
        scene.update(1 / 30)


def body_cells(glyph: np.ndarray) -> int:
    return int(((glyph >= g.RAMP_FIRST) & (glyph <= g.EDGE_FWD)).sum())


class ModelTests(unittest.TestCase):
    def test_mesh_is_finite_and_has_unit_normals(self) -> None:
        self.assertTrue(np.isfinite(MESH.points).all())
        self.assertTrue(np.allclose(np.linalg.norm(MESH.normals, axis=1), 1.0, atol=1e-4))
        self.assertTrue(MESH.emissive.any())

    def test_mouth_and_eye_patch_are_holes(self) -> None:
        contours = shape.all_contours()
        mouth = np.array([shape.point_to_model((150.0, 400.0))])
        patch = np.array([shape.point_to_model((445.0, 370.0))])
        head = np.array([shape.point_to_model((200.0, 200.0))])
        self.assertFalse(model.inside_mask(mouth, contours)[0])
        self.assertFalse(model.inside_mask(patch, contours)[0])
        self.assertTrue(model.inside_mask(head, contours)[0])

    def test_tail_moves_and_head_does_not_follow_it(self) -> None:
        tail = np.array([shape.point_to_model((640.0, 200.0))])
        head = np.array([shape.point_to_model((120.0, 220.0))])
        self.assertGreater(model.tail_weight(tail)[0], 0.9)
        self.assertEqual(model.tail_weight(head)[0], 0.0)


class SceneTests(unittest.TestCase):
    def test_every_density_draws_a_whale_with_an_eye(self) -> None:
        scene = Scene(MESH)
        advance(scene, INTRO_SECONDS + 0.5)
        for index, cell in enumerate(DENSITIES):
            scene.set_density(index)
            glyph, color = scene.frame()
            self.assertEqual(glyph.shape, (scene.rows, scene.cols))
            self.assertGreater(body_cells(glyph) * cell * cell, 120_000)
            self.assertIn(g.EYE, glyph)
            self.assertLess(int(color.max()), g.COLOR_COUNT)

    def test_it_actually_animates(self) -> None:
        scene = Scene(MESH)
        advance(scene, INTRO_SECONDS + 0.5)
        first = scene.frame()[0]
        advance(scene, 0.5)
        self.assertGreater(int((first != scene.frame()[0]).sum()), 300)

    def test_pause_freezes_time(self) -> None:
        scene = Scene(MESH)
        scene.paused = True
        advance(scene, 1.0)
        self.assertEqual(scene.time, 0.0)

    def test_breach_sinks_splashes_and_returns(self) -> None:
        scene = Scene(MESH)
        advance(scene, INTRO_SECONDS + 0.5)
        surface = body_cells(scene.frame()[0])
        scene.breach()
        advance(scene, BREACH_SECONDS * 0.33)
        self.assertLess(body_cells(scene.frame()[0]), surface * 0.25)
        self.assertGreater(int((scene.particles.life > 0).sum()), 100)
        advance(scene, BREACH_SECONDS)
        self.assertIsNone(scene.breach_start)
        self.assertGreater(body_cells(scene.frame()[0]), surface * 0.6)

    def test_long_run_with_spin_and_extreme_views(self) -> None:
        scene = Scene(MESH)
        scene.toggle_mode()
        for _ in range(60):
            scene.zoom_by(1.5)
            scene.rotate(0.7, 0.4)
            advance(scene, 0.5)
            scene.frame()
        self.assertLessEqual(scene.zoom, 1.3)
        self.assertLessEqual(abs(scene.user_pitch), 1.1)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pygame.init()

    def test_every_command_style_and_theme_renders(self) -> None:
        renderer = Renderer(Scene(MESH))
        advance(renderer.scene, INTRO_SECONDS + 0.2)
        names = [c[0] for c in COMMANDS] + list(KEYS.values())
        for name in names:
            self.assertTrue(renderer.command(name), name)
        for style in range(len(g.STYLES)):
            for theme in range(len(g.THEMES)):
                renderer.style_index, renderer.theme_index = style, theme
                renderer.draw()
        self.assertFalse(renderer.command("nonsense"))

    def test_buttons_fit_on_screen(self) -> None:
        renderer = Renderer(Scene(MESH))
        for rect, _ in renderer.button_rects:
            self.assertTrue(renderer.canvas.get_rect().contains(rect))


class WindowTests(unittest.TestCase):
    def _choose_with(self, key: int) -> str | None:
        window = Window()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
        return choose(window, Renderer(Scene(MESH)))

    def test_chooser_offers_both_modes(self) -> None:
        self.assertEqual(self._choose_with(pygame.K_1), "app")
        self.assertEqual(self._choose_with(pygame.K_2), "web")
        self.assertIsNone(self._choose_with(pygame.K_ESCAPE))

    def test_app_loop_runs_and_exits(self) -> None:
        run_app(renderer=Renderer(Scene(MESH)), max_seconds=0.5)


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(0)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.source.stop.set()
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path: str, headers: dict[str, str] | None = None):
        request = urllib.request.Request(self.url + path, headers=headers or {})
        return urllib.request.urlopen(request, timeout=15)

    def status(self, path: str, headers: dict[str, str] | None = None) -> int:
        try:
            with self.get(path, headers) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code

    def test_page_uses_no_javascript(self) -> None:
        with self.get("/") as response:
            html = response.read().decode()
        self.assertIn('src="/stream"', html)
        self.assertNotIn("<script", html)

    def test_stream_delivers_jpeg_frames(self) -> None:
        with self.get("/stream") as response:
            self.assertIn("multipart/x-mixed-replace", response.headers["Content-Type"])
            chunk = response.read(4000)
        self.assertIn(b"Content-Type: image/jpeg", chunk)
        self.assertIn(b"\xff\xd8\xff", chunk)

    def test_commands_are_whitelisted(self) -> None:
        self.assertEqual(self.status("/do?cmd=breach"), 204)
        self.assertEqual(self.status("/do?cmd=zoom_in"), 204)
        self.assertEqual(self.status("/do?cmd=rm_rf"), 400)
        self.assertEqual(self.status("/../main.py"), 404)

    def test_other_sites_cannot_drive_it(self) -> None:
        self.assertEqual(self.status("/do?cmd=quit", {"Sec-Fetch-Site": "cross-site"}), 403)
        self.assertEqual(self.status("/", {"Host": "evil.example"}), 403)
        self.assertFalse(self.server.source.stop.is_set())


if __name__ == "__main__":
    unittest.main()
