# ABYSS: a 3D glyph whale

A chunky, glowing, 3D "ASCII" whale that swims, spouts, blinks and breaches.
Written entirely in Python.

![The whale swimming, diving and bursting out of the sea](docs/preview.gif)

No letters, no digits, no squinting at a wall of tiny characters. Every cell is a
bold hand-drawn glyph (voxel, blade or orb) with real lighting and a neon glow.

## Run it

**Windows:** double-click `run.bat`. The first run sets everything up.

**Anywhere else, or by hand:**

```
git clone https://github.com/isaiahagi/whale.git
cd whale
python -m pip install -r requirements.txt
python main.py
```

You get a start screen where you pick:

| Choice | What happens | Skip the menu with |
|---|---|---|
| **Desktop app** | Opens in its own window | `python main.py --app` |
| **Browser** | Runs a local server and opens your browser | `python main.py --web` |

Browser mode listens only on `127.0.0.1` (this computer). Use `--port 9000` to
change the port and `--no-open` to stop it opening a tab. Stop it with the
**STOP SERVER** button or `Ctrl+C`.

## Make a standalone .exe (Windows)

```
python -m pip install -r requirements.txt pyinstaller
python build_exe.py
```

This writes `dist/ABYSS.exe`, a single file with Python bundled inside. Double-click
it for the same start screen. In browser mode it shows a small control window; close it
or press **STOP SERVER** to quit. The first window takes a few seconds to appear, and
because the file is not code-signed, Windows SmartScreen may warn about it.

## Controls (desktop app)

| Key | Action | Key | Action |
|---|---|---|---|
| `Space` | Breach | `D` | Detail level |
| `S` | Spout | `B` | Glow on/off |
| `M` | Swim / spin | `P` | Pause |
| `G` | Glyph style | `R` | Reset view |
| `T` | Colour theme | `H` | Hide controls |
| Arrows, mouse drag | Rotate | `F` | Fullscreen |
| `+` `-`, scroll | Zoom | `Esc` | Quit |

Browser mode has the same actions as on-page buttons. It does not support
keyboard shortcuts or mouse dragging, because the page contains no JavaScript.

**Glyphs:** VOXEL, BLADE, ORB. **Themes:** DEEPSEEK, INFERNO, TOXIC, GHOST.

![Start-up view with the control bar](docs/screenshot.png)

## How it works

1. `shape.py`: a hand-shaped 2D outline of the whale (curled body, two-lobed tail,
   open mouth, eye patch).
2. `model.py`: inflates that outline into a 3D point cloud with surface normals
   and extruded side walls.
3. `scene.py`: bends the tail and flipper, rotates and lights the points, keeps the
   nearest one per cell (a z-buffer) and picks a glyph and colour. Also the sea,
   spout, bubbles, splashes and the intro.
4. `glyphs.py` / `render.py`: draws the glyph sprites, background, glow and HUD.
5. `app.py` shows those pictures in a window. `web.py` streams the same pictures to
   the browser as MJPEG.

## Tests

```
python -m unittest discover -s tests -v
```

## Notes

- Tested on Windows 11 with Python 3.13. macOS and Linux have not been tried.
- If it feels slow, press `D` for a coarser grid or `B` to turn off the glow.
- The whale is a fan-made nod to the DeepSeek logo, drawn from scratch. This
  project is not affiliated with or endorsed by DeepSeek, and the DeepSeek name
  and logo belong to their owner.
