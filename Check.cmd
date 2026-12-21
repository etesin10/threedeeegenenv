@echo off
REM Double click: checks whether this PC has what is needed (Blender, ComfyUI, models, LLM) and says what is missing. It changes nothing.
title Escenas3D - check setup
cd /d "%~dp0"
call scripts\py.cmd scripts\check_setup.py %*
echo.
pause
