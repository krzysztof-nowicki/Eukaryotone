@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" demo_app.py %*
) else (
    python demo_app.py %*
)
