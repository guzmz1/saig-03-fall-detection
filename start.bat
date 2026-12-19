@echo off
cd /d "%~dp0"
echo ============================================================
echo   #03 Fall Detection Offline Demo Server
echo   Opening browser: http://127.0.0.1:8003
echo   Keep this window open while using the app.
echo ============================================================
python app.py
pause
