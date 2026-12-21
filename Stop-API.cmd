@echo off
REM Double click: shuts down the local Escenas3D API. If you opened it on another port:  Stop-API.cmd --port 8770
title Stop Escenas3D API
cd /d "%~dp0"
call scripts\py.cmd -u scripts\api.py --stop %*
if errorlevel 1 pause
