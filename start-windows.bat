@echo off
rem Starts Vanishing Act on Windows. The first time (or after a broken install) it sets up first.
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
title Vanishing Act
if not exist "vanishing_act\app.py" goto not_unzipped
".venv\Scripts\python.exe" -c "" >nul 2>&1 || goto setup
if not exist "models\hand_landmarker.task" goto setup
if not exist "models\selfie_segmenter.tflite" goto setup
goto start
:setup
call "%~dp0setup-windows.bat" || goto stopped
echo Starting Vanishing Act...
echo.
:start
".venv\Scripts\python.exe" -m vanishing_act %*
if errorlevel 1 goto stopped
exit /b 0
:not_unzipped
echo Unzip the folder first: right-click vanishing-act-main.zip, choose Extract All, then
echo double-click start-windows in the folder it creates.
:stopped
rem Keep the window open so the message can be read.
echo.
pause
exit /b 1
