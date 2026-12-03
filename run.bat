@echo off
rem Double-click to run. Creates a local virtual environment the first time.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Setting up for the first time...
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo Python 3.10 or newer is required: https://www.python.org/downloads/
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import numpy, pygame, PIL" 2>nul || ".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 pause
