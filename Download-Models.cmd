@echo off
REM Double click: downloads into ComfyUI the models that are missing (about 24 GB). If it is cut, it resumes where it was.
REM Only look:  Download-Models.cmd --check      Another folder:  Download-Models.cmd --folder D:/ComfyUI/models
title Escenas3D - download models
cd /d "%~dp0"
call scripts\py.cmd scripts\download_models.py %*
echo.
pause
