@echo off
REM Doble clic: descarga a ComfyUI los modelos que falten (unos 24 GB). Si se corta, sigue donde iba.
REM Solo mirar:  Descargar-Modelos.cmd --comprobar      Otra carpeta:  Descargar-Modelos.cmd --carpeta D:/ComfyUI/models
title Escenas3D - descargar modelos
cd /d "%~dp0"
call scripts\py.cmd scripts\descargar_modelos.py %*
echo.
pause
