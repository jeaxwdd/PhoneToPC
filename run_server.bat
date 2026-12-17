@echo off
cd /d "%~dp0server"
echo PhoneToPC - Starting Server
echo ============================
py -3.12 -m pip install -r requirements.txt >nul 2>&1
echo.
echo Starting server with modern UI...
py -3.12 server.py --provider dml --no-preview
pause