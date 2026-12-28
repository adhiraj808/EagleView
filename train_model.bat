@echo off
SETLOCAL
title EagleView training
cd /d "%~dp0"

set "PYTHON_EXE=backend\venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] backend\venv not found. See README.md for setup.
    pause
    exit /b 1
)
if not exist "training\datasets\eagleview\hidden.yaml" (
    echo [ERROR] The dataset is not ready. Run training\build_dataset.py and training\make_hidden.py first.
    pause
    exit /b 1
)

echo [EagleView] Training takes several hours. Keep the charger in and the lid open.
echo [EagleView] You can close this window at any time. Open train_model.bat again to continue.
echo.
"%PYTHON_EXE%" training\train.py --preset laptop
if errorlevel 1 (
    echo.
    echo [STOPPED] Training did not finish. Close other programs and open train_model.bat again to continue.
    pause
    exit /b 1
)

echo.
echo [EagleView] Training finished. Comparing the new model with the old one...
"%PYTHON_EXE%" training\evaluate.py --baseline
pause
