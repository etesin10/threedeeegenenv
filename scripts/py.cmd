@echo off
REM Runs the Python of the project's .venv. If it does not exist (fresh clone), it creates it
REM and installs requirements.txt the first time. Usage: scripts\py.cmd scripts\scene.py [options]
setlocal
set "ROOT=%~dp0.."
set "VPY=%ROOT%\.venv\Scripts\python.exe"
if exist "%VPY%" goto :run

echo [Escenas3D] There is no .venv in "%ROOT%". Creating it (first time only, 1-3 min)...
set "BASE="
REM the first one that really starts: Python 3.12, any other from the launcher, or the one on the PATH
py -3.12 -c "" >nul 2>nul && set "BASE=py -3.12"
if not defined BASE (py -3 -c "" >nul 2>nul && set "BASE=py -3")
if not defined BASE (python -c "" >nul 2>nul && set "BASE=python")
if not defined BASE (
  echo [Escenas3D] ERROR: Python not found. Install Python 3.12 from python.org and run again.
  exit /b 1
)
%BASE% -m venv "%ROOT%\.venv" || (echo [Escenas3D] ERROR creating .venv & exit /b 1)
"%VPY%" -m pip install --upgrade pip -q
"%VPY%" -m pip install -r "%ROOT%\requirements.txt" || (echo [Escenas3D] ERROR installing requirements.txt & exit /b 1)
echo [Escenas3D] Environment ready.
if "%~1"=="--install-only" exit /b 0

:run
if "%~1"=="--install-only" (echo [Escenas3D] The .venv already exists. & exit /b 0)
cd /d "%ROOT%"
"%VPY%" %*
exit /b %ERRORLEVEL%
