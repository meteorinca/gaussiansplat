@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo Please run the one-time setup steps in README.md first.
    pause
    exit /b 1
)

echo Starting GaussianSplat Local...
".venv\Scripts\python.exe" -m app.main %*
if errorlevel 1 (
    echo.
    echo [ERROR] Server exited with an error.
    pause
)
