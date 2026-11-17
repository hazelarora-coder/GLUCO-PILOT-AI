@echo off
rem Double-click this file to start the GLUCO-PILOT AI website.
rem Keep this window open while you use the website. Close it to stop.
cd /d "%~dp0"
title GLUCO-PILOT AI website (keep this window open)
echo Starting GLUCO-PILOT AI... the browser opens in a few seconds.
echo Keep this window open while you use the website.
start "" /b cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8050/"
"engine\.venv\Scripts\python.exe" dashboard\server.py
echo.
echo The website stopped. Press any key to close this window.
pause >nul
