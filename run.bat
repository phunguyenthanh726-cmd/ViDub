@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ViDub] Khong tim thay .venv. Vui long chay:
    echo   py -3.13 -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m app %*
pause
