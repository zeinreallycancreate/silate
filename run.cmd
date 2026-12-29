@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>&1
if errorlevel 1 (
    echo Install uv with winget install --id astral-sh.uv -e
    echo Then open a fresh terminal and launch Silate again.
    pause
    exit /b 1
)
uv sync --frozen --no-dev
if errorlevel 1 (
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m silate %*
