"""Browser mode: Python renders every frame and streams it as MJPEG.

No JavaScript. The page is one <img> showing the live stream, plus links that
send commands. The server only listens on this computer (127.0.0.1).
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time
import webbrowser
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pygame
from PIL import Image

from .model import Mesh
from .render import COMMANDS, Renderer
from .scene import HEIGHT, WIDTH, Scene

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
STREAM_FPS = 30

EXTRA_COMMANDS: tuple[tuple[str, str], ...] = (
    ("left", "&#9664; TURN"), ("right", "TURN &#9654;"),
    ("up", "&#9650; TILT"), ("down", "TILT &#9660;"),
    ("zoom_in", "ZOOM +"), ("zoom_out", "ZOOM &minus;"),
)


def page() -> str:
    def link(command: str, label: str, extra: str = "") -> str:
        return f'<a class="b {extra}" href="/do?cmd={command}" target="sink">{label}</a>'

    main = "".join(link(name, label) for name, label, _ in COMMANDS)
    moves = "".join(link(name, label, "s") for name, label in EXTRA_COMMANDS)
    quit_button = link("quit", "STOP SERVER", "s q")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ABYSS - 3D glyph whale</title>
<style>
 html,body{{margin:0;min-height:100%;background:#03050f;color:#e8f0ff;
   font:700 14px Bahnschrift,"DejaVu Sans",Arial,sans-serif}}
 main{{display:flex;flex-direction:column;align-items:center;gap:12px;padding:12px;box-sizing:border-box}}
 img{{width:min(100%,{WIDTH}px,calc((100vh - 150px) * {WIDTH / HEIGHT}));
   aspect-ratio:{WIDTH}/{HEIGHT};border:2px solid #223a9c;box-shadow:0 0 50px #2036a055}}
 nav{{display:flex;flex-wrap:wrap;justify-content:center;gap:8px}}
 .b{{color:#fff;text-decoration:none;border:2px solid #4d6bfe;padding:10px 16px;background:#060a1a}}
 .b:hover,.b:focus-visible{{background:#4d6bfe}}
 .b:active{{transform:translateY(2px)}}
 .s{{padding:6px 12px;font-size:12px;border-color:#2c4099}}
 .q{{border-color:#a33b4d}} .q:hover{{background:#a33b4d}}
 iframe{{display:none}}
</style></head><body><main>
<img src="/stream" alt="Animated 3D glyph-art whale swimming above the sea">
<nav>{main}</nav>
<nav>{moves}{quit_button}</nav>
<iframe name="sink" title="commands"></iframe>
</main></body></html>"""


class FrameSource:
    """One thread owns pygame: it renders and publishes JPEG frames."""

    def __init__(self, mesh: Mesh | None = None) -> None:
        self.renderer = Renderer(Scene(mesh))
        self.commands: deque[str] = deque(maxlen=64)
        self.viewers = 0
        self.frame = b""
        self.number = 0
        self.stop = threading.Event()
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self._run, name="renderer", daemon=True)

    @contextmanager
    def watching(self) -> Iterator[None]:
        """Count a viewer so the renderer only works while someone is looking."""
        with self.condition:
            self.viewers += 1
        try:
            yield
        finally:
            with self.condition:
                self.viewers -= 1

    def encode(self) -> bytes:
        canvas = self.renderer.draw(buttons=False)
        image = Image.frombuffer("RGB", canvas.get_size(),
                                 pygame.image.tobytes(canvas, "RGB"), "raw", "RGB", 0, 1)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=86, subsampling=0)
        return buffer.getvalue()

    def _run(self) -> None:
        last = time.perf_counter()
        while not self.stop.is_set():
            start = time.perf_counter()
            if self.viewers == 0 and self.number:
                last = start
                time.sleep(0.1)       # nobody watching: stay idle
                continue
            while self.commands:
                self.renderer.command(self.commands.popleft())
            self.renderer.scene.update(start - last)
            last = start
            data = self.encode()
            with self.condition:
                self.frame = data
                self.number += 1
                self.condition.notify_all()
            time.sleep(max(0.0, 1.0 / STREAM_FPS - (time.perf_counter() - start)))

    def next_frame(self, after: int) -> tuple[int, bytes]:
        with self.condition:
            self.condition.wait_for(lambda: self.number > after or self.stop.is_set(), timeout=2.0)
            return self.number, self.frame


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows address reuse would let two servers share one port.
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: tuple[str, int], source: FrameSource) -> None:
        self.source = source
        super().__init__(address, Handler)

    def handle_error(self, request: object, client_address: object) -> None:
        # The windowed .exe has no stderr to report to.
        if sys.stderr is not None and not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)  # type: ignore[arg-type]


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _local_host(self) -> bool:
        """Refuse requests aimed at us through some other host name."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost")

    def _same_origin(self) -> bool:
        """Other websites must not be able to drive or stop the server."""
        return self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")

    def do_GET(self) -> None:
        if not self._local_host():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        url = urlsplit(self.path)
        if url.path == "/":
            self._send(page().encode("utf-8"), "text/html; charset=utf-8")
        elif url.path == "/frame.jpg":
            with self.server.source.watching():
                _, data = self.server.source.next_frame(self.server.source.number)
            self._send(data, "image/jpeg")
        elif url.path == "/stream":
            self._stream()
        elif url.path == "/do":
            self._command(parse_qs(url.query).get("cmd", [""])[0])
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _send(self, body: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _command(self, name: str) -> None:
        known = {c[0] for c in COMMANDS} | {c[0] for c in EXTRA_COMMANDS}
        if not self._same_origin():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if name not in known and name != "quit":
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()
        if name == "quit":
            self.server.source.stop.set()
        else:
            self.server.source.commands.append(name)

    def _stream(self) -> None:
        source = self.server.source
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        number = 0
        try:
            with source.watching():
                while not source.stop.is_set():
                    number, data = source.next_frame(number)
                    if not data:
                        continue
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
        except ConnectionError:
            pass


def create_server(port: int = DEFAULT_PORT, mesh: Mesh | None = None) -> Server:
    """Start the renderer and bind. Falls back to a free port if `port` is busy."""
    pygame.font.init()
    source = FrameSource(mesh)
    try:
        server = Server((HOST, port), source)
    except OSError:
        server = Server((HOST, 0), source)
    source.thread.start()
    return server


def run_web(port: int = DEFAULT_PORT, open_browser: bool = True,
            mesh: Mesh | None = None) -> None:
    print("Building the whale...")
    server = create_server(port, mesh)
    url = f"http://{HOST}:{server.server_address[1]}/"
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    print(f"\n  ABYSS is live at  {url}\n  Press Ctrl+C here (or STOP SERVER on the page) to quit.\n")
    if open_browser:
        webbrowser.open(url)
    try:
        if sys.stdout is None:        # no console (the .exe): show a window instead
            from .panel import show_panel
            show_panel(url, server.source.stop)
        else:
            while not server.source.stop.wait(0.25):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        server.source.stop.set()
        server.shutdown()
        server.server_close()
        server.source.thread.join(timeout=2)
        print("Stopped.")
