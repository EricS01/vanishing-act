@echo off
rem One-time setup for Windows: Python environment + model files. start-windows.bat runs this by itself.
rem Python comes from uv (https://docs.astral.sh/uv/), which downloads its own copy, so nothing needs to be
rem installed first. Set PYTHON to use a Python you already have instead.
setlocal
cd /d "%~dp0"
set "NET=Check your internet connection and try again."

if /i not "%PROCESSOR_ARCHITECTURE%"=="AMD64" (
  set "MSG=Vanishing Act needs a PC with an Intel or AMD processor. Windows on ARM (for example Snapdragon laptops) is not supported."
  goto fail
)
where curl >nul 2>&1 || goto old_windows
where tar >nul 2>&1 || goto old_windows

echo Setting up Vanishing Act. This takes a few minutes the first time...

rem uv: use one already installed, otherwise download it into .tools\ (nothing outside this folder).
set "UV=uv"
where uv >nul 2>&1 && goto have_uv
set "UV=%CD%\.tools\uv.exe"
if exist "%UV%" goto have_uv
echo Step 1 of 3: downloading the installer tool...
if not exist .tools mkdir .tools
curl -sSfL -o .tools\uv.zip https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip || goto fail_uv
tar -xf .tools\uv.zip -C .tools || goto fail_uv
del .tools\uv.zip
if not exist "%UV%" goto fail_uv
:have_uv
rem Keep uv's download cache inside this folder, and delete it when setup finishes.
set "UV_CACHE_DIR=%CD%\.tools\cache"

echo Step 2 of 3: installing Python and the app's building blocks...
if not exist .venv goto make_venv
".venv\Scripts\python.exe" -c "" >nul 2>&1 && goto install
rem Left over from an interrupted setup, or its Python is gone.
rmdir /s /q .venv
:make_venv
if defined PYTHON goto own_python
rem Always uv's own Python 3.12 (the tested version), never whatever else is on the PC.
set "UV_PYTHON_PREFERENCE=only-managed"
"%UV%" venv -q --python 3.12 .venv || goto fail_python
set "UV_PYTHON_PREFERENCE="
goto install
:own_python
"%UV%" venv -q --python "%PYTHON%" .venv || goto fail_python
:install
"%UV%" pip install -q --python .venv\Scripts\python.exe -r requirements.txt || goto fail_packages
"%UV%" cache clean -q >nul 2>&1

echo Step 3 of 3: downloading the hand and person detection models...
if not exist models mkdir models
set "B=https://storage.googleapis.com/mediapipe-models"
call :get hand_landmarker.task %B%/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task || goto fail
call :get selfie_segmenter.tflite %B%/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite || goto fail

if exist "%ProgramFiles%\obs-studio\bin\64bit\obs64.exe" goto done
echo.
echo Note: OBS was not found. You need it for the virtual camera:
echo       download it from https://obsproject.com and install it (Step 1 in the README).
:done
echo.
echo Setup done.
exit /b 0

:get
if exist "models\%1" exit /b 0
curl -sSfL -o "models\%1.part" "%2" && move /y "models\%1.part" "models\%1" >nul && exit /b 0
set "MSG=Could not download %1. %NET%"
exit /b 1

:old_windows
set "MSG=This needs Windows 10 (version 1803 or newer) or Windows 11."
goto fail
:fail_uv
set "MSG=Could not download the installer tool. %NET%"
goto fail
:fail_python
set "MSG=Could not install Python. %NET%"
goto fail
:fail_packages
set "MSG=Could not install the required packages. %NET%"
goto fail
:fail
echo.
echo Setup stopped: %MSG%
echo.
exit /b 1
