@echo off
SETLOCAL EnableDelayedExpansion

echo [EagleView] Starting launcher...

:: Check if port 8000 is already in use
netstat -ano | findstr :8000 > nul
if %errorlevel% equ 0 (
    echo [ERROR] Port 8000 is already occupied.
    echo [HINT] Is another instance of EagleView already running?
    pause
    exit /b
)

:: Navigate to backend
cd /d "%~dp0backend"

:: The project's own environment has the GPU packages, so prefer it
if exist "venv\Scripts\python.exe" (
    set "PYTHON_EXE=venv\Scripts\python.exe"
    echo [INFO] Using backend\venv.
) else (
    set "PYTHON_EXE=python"
    echo [INFO] backend\venv not found, using system python. See README.md for setup.
)

if not exist "models\eagleview.pt" (
    echo [WARNING] No trained model at backend\models\eagleview.pt. Train one first, see README.md.
)

start "" cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:8000"
echo [EagleView] Starting server...
%PYTHON_EXE% app.py

if %errorlevel% neq 0 (
    echo [CRITICAL] Server crashed or failed to start.
    pause
)
