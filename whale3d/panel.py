"""A small control window for browser mode when there is no console.

Without it, closing the browser tab would leave the server running unseen.
"""

from __future__ import annotations

import base64
import io
import threading
import tkinter as tk
import webbrowser

from .icon import whale_icon

TITLE = "ABYSS server"
BACKGROUND, ACCENT, DANGER, TEXT = "#03050f", "#4d6bfe", "#a33b4d", "#e8f0ff"


def show_panel(url: str, stop: threading.Event) -> None:
    """Block until the person stops the server, here or from the web page."""
    root = tk.Tk()
    root.title(TITLE)
    root.configure(bg=BACKGROUND, padx=28, pady=20)
    root.resizable(False, False)
    png = io.BytesIO()
    whale_icon(size=64).save(png, "PNG")
    icon = tk.PhotoImage(data=base64.b64encode(png.getvalue()))
    root.iconphoto(True, icon)

    def label(text: str, size: int, color: str) -> None:
        tk.Label(root, text=text, bg=BACKGROUND, fg=color,
                 font=("Bahnschrift", size, "bold")).pack(pady=3)

    def button(text: str, color: str, command) -> None:
        tk.Button(root, text=text, command=command, bg=color, fg="white",
                  activebackground=TEXT, activeforeground=BACKGROUND, relief="flat",
                  font=("Bahnschrift", 11, "bold"), width=22, pady=5).pack(pady=4)

    label("ABYSS is live in your browser", 14, TEXT)
    label(url, 11, "#8fb0ff")
    button("OPEN IN BROWSER", ACCENT, lambda: webbrowser.open(url))
    button("STOP SERVER", DANGER, stop.set)
    root.protocol("WM_DELETE_WINDOW", stop.set)

    def watch() -> None:
        if stop.is_set():
            root.destroy()
        else:
            root.after(200, watch)

    watch()
    root.mainloop()
