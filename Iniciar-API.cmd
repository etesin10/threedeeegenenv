@echo off
REM Doble clic: abre la API local de Escenas3D (solo este PC). Otro puerto:  Iniciar-API.cmd --puerto 8770
title Escenas3D API
cd /d "%~dp0"
call scripts\py.cmd -u scripts\api.py %*
echo.
pause
