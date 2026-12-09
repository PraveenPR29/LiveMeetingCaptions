@echo off
REM One-time setup: Python environment, Whisper model, Electron.
cd /d "%~dp0"
echo === Live Meeting Captions setup ===

set PY=
for %%V in (3.11 3.12) do if not defined PY (py -%%V -c "import sys" >nul 2>&1 && set PY=py -%%V)
if not defined PY (echo Python 3.11 or 3.12 is required: https://www.python.org/downloads/ & pause & exit /b 1)

if not exist backend\.venv (%PY% -m venv backend\.venv)
backend\.venv\Scripts\python.exe -m pip install --upgrade pip -q
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -q || (echo pip install failed & pause & exit /b 1)

echo Downloading Whisper "small" model (about 240 MB, one time)...
backend\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'backend'); from session import ensure_model; ensure_model('small', print)"

where npm >nul 2>&1 || (echo Node.js is required: https://nodejs.org & pause & exit /b 1)
pushd app && call npm install --no-fund --no-audit && popd

echo.
echo Setup complete. Double-click "Start Live Captions.bat" to run.
pause
