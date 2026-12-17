@echo off
cd /d "%~dp0"
echo Starting Telco Churn on http://127.0.0.1:8000 ...
py -3.13 -m app.launch
pause
