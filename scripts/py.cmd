@echo off
REM Ejecuta el Python del entorno .venv del proyecto. Si no existe (clon nuevo), lo crea
REM e instala requirements.txt la primera vez. Uso: scripts\py.cmd scripts\escena.py [opciones]
setlocal
set "RAIZ=%~dp0.."
set "VPY=%RAIZ%\.venv\Scripts\python.exe"
if exist "%VPY%" goto :ejecutar

echo [Escenas3D] No hay entorno .venv en "%RAIZ%". Creandolo (solo la primera vez, 1-3 min)...
set "BASE="
REM el primero que arranque de verdad: Python 3.12, cualquier otro del lanzador, o el del PATH
py -3.12 -c "" >nul 2>nul && set "BASE=py -3.12"
if not defined BASE (py -3 -c "" >nul 2>nul && set "BASE=py -3")
if not defined BASE (python -c "" >nul 2>nul && set "BASE=python")
if not defined BASE (
  echo [Escenas3D] ERROR: no encuentro Python. Instala Python 3.12 desde python.org y vuelve a ejecutar.
  exit /b 1
)
%BASE% -m venv "%RAIZ%\.venv" || (echo [Escenas3D] ERROR creando .venv & exit /b 1)
"%VPY%" -m pip install --upgrade pip -q
"%VPY%" -m pip install -r "%RAIZ%\requirements.txt" || (echo [Escenas3D] ERROR instalando requirements.txt & exit /b 1)
echo [Escenas3D] Entorno listo.
if "%~1"=="--solo-instalar" exit /b 0

:ejecutar
if "%~1"=="--solo-instalar" (echo [Escenas3D] El entorno .venv ya existe. & exit /b 0)
cd /d "%RAIZ%"
"%VPY%" %*
exit /b %ERRORLEVEL%
