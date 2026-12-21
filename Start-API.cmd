@echo off
REM Double click: opens the local Escenas3D API (this PC only). Another port:  Start-API.cmd --port 8770
REM To shut it down: Ctrl+C, close the window or Stop-API.cmd
title Escenas3D API
cd /d "%~dp0"
call scripts\py.cmd -u scripts\api.py %*
if errorlevel 1 pause
