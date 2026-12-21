@echo off
REM Doble clic: procesa todas las carpetas pendientes de 01_entrada.
REM Opciones:  Escena.cmd --escena cocina_retro --llm ninguno --revision pausas
title Escenas3D
cd /d "%~dp0"
call scripts\py.cmd -u scripts\escena.py %*
echo.
pause
