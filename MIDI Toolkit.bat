@echo off
rem Double-click to open the MIDI Toolkit window.
rem The first run downloads what it needs (a minute or two); later runs start straight away.
setlocal
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
  echo This program needs "uv" to set itself up. Install it once by pasting this
  echo line into PowerShell, then double-click this file again:
  echo.
  echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  echo.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\midikit-gui.exe" echo Setting up for the first time, please wait...
uv sync --all-extras --quiet
if errorlevel 1 (
  echo.
  echo Setup failed. The messages above say why.
  pause
  exit /b 1
)

start "" ".venv\Scripts\midikit-gui.exe"
