@echo off
REM White OLED EL Spectrum Fitter — Windows launcher
REM Double-click this file to start the server and open the browser

cd /d "%~dp0"

set PORT=5002

REM Check Python
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python not found. Please install Python 3.
    pause
    exit /b 1
)

REM Install dependencies if needed
python -c "import flask" 2>nul || python -m pip install -r requirements.txt

echo Starting White OLED EL Spectrum Fitter on http://localhost:%PORT%
echo Press Ctrl+C to stop.
echo.

REM Open browser after short delay
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:%PORT%"

REM Start server
python -c "from app import app; app.config['TEMPLATES_AUTO_RELOAD']=True; app.run(debug=False, port=%PORT%)"

pause
