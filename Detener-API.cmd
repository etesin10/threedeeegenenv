@echo off
REM Doble clic: apaga la API local de Escenas3D. Si la abriste en otro puerto:  Detener-API.cmd --puerto 8770
title Detener Escenas3D API
cd /d "%~dp0"
call scripts\py.cmd -u scripts\api.py --detener %*
if errorlevel 1 pause
