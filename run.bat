@echo off
title Emotion Recognition

cd /d "%~dp0"

rem Check if venv exists
if not exist "venv\Scripts\python.exe" (
    echo [1/2] Creating virtual environment...
    python -m venv venv
    echo [2/2] Installing dependencies...
    venv\Scripts\python.exe -m pip install -r requirements.txt -q
    echo.
    echo Setup complete. Starting...
    echo.
)

rem Run modes:
rem   (no arg)        -> camera realtime (default fullscreen)
rem   --no-fullscreen -> windowed mode
rem   build           -> collect and label real faces from a folder
rem   train           -> train + evaluate on fixed test set
if "%1"=="build" (
    venv\Scripts\python.exe build_dataset.py %2 %3 %4 %5 %6
    pause
    exit /b
)
if "%1"=="train" (
    venv\Scripts\python.exe train.py %2 %3 %4 %5 %6 %7 %8
    pause
    exit /b
)

rem Default: camera realtime recognition
venv\Scripts\python.exe emotion_recognition.py %*
pause
