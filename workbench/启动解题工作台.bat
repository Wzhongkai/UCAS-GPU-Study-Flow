@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
if exist "..\run.py" (
    python -B ..\run.py
) else (
    python -B app.py
)
if errorlevel 1 pause
