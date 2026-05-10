@echo off
:: Move to the directory where this script is located
cd /d "%~dp0"

echo Starting SentryEye: Harmful Detection System...
echo ----------------------------------------------
echo Ensuring backend is running at http://127.0.0.1:8000
echo Press Ctrl+C to stop the server.
echo ----------------------------------------------

:: Run the FastAPI server
python app.py

pause
