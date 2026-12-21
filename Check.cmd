@echo off
REM Doble clic: revisa si este equipo tiene lo necesario (Blender, ComfyUI, modelos, LLM) y dice que falta. No cambia nada.
title Escenas3D - comprobar equipo
cd /d "%~dp0"
call scripts\py.cmd scripts\comprobar_equipo.py %*
echo.
pause
