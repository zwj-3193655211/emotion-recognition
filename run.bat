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

:: 选择运行模式
::   run                   -> 摄像头实时识别（默认全屏）
::   run --no-fullscreen   -> 窗口模式
::   build                -> 从图片文件夹采集真实人脸并打标签
::   train                -> 训练 + 固定测试集评估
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

:: 默认：摄像头实时识别
venv\Scripts\python.exe emotion_recognition.py %*
pause
