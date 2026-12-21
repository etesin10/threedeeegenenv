@echo off
REM Double click: processes every pending folder in 01_input.
REM Options:  Scene.cmd --scene retro_kitchen --llm none --review-mode pauses
title Escenas3D
cd /d "%~dp0"
call scripts\py.cmd -u scripts\scene.py %*
echo.
pause
