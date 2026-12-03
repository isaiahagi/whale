"""Build dist/ABYSS.exe, a single double-click file (Windows).

    python -m pip install -r requirements.txt pyinstaller
    python build_exe.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from whale3d.icon import whale_icon

ROOT = Path(__file__).resolve().parent
ICON = ROOT / "build" / "abyss.ico"


def make_icon(path: Path = ICON) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    whale_icon().save(path, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    return path


def main() -> None:
    import PyInstaller.__main__

    os.chdir(ROOT)
    arguments = [
        "main.py",
        "--name", "ABYSS",
        "--onefile",
        "--windowed",
        "--icon", str(make_icon()),
        "--noconfirm",
        "--clean",
    ]
    # Big libraries that may be installed but are never imported by the app.
    for unused in ("scipy", "matplotlib", "pandas", "IPython", "pytest"):
        arguments += ["--exclude-module", unused]
    PyInstaller.__main__.run(arguments)

    exe = ROOT / "dist" / "ABYSS.exe"
    print(f"\nBuilt {exe.relative_to(ROOT)} ({exe.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
