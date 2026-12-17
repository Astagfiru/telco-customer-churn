@echo off
cd /d "%~dp0"
echo Starting Telco Churn Telemetry Engine on http://127.0.0.1:8000 ...
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start "" http://127.0.0.1:8000"
py -3.13 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
pause
