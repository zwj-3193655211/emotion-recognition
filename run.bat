@echo off
chcp 65001 >nul
title Emotion Recognition

cd /d "%~dp0"

:: Check if venv exists
if not exist "venv\Scripts\python.exe" (
    echo [1/2] Creating virtual environment...
    python -m venv venv
    echo [2/2] Installing dependencies...
    venv\Scripts\python.exe -m pip install -r requirements.txt -q
    echo.
    echo Setup complete. Starting...
    echo.
)

:: Run
venv\Scripts\python.exe emotion_recognition.py %*
pause
