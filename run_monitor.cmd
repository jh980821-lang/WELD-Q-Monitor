@echo off
rem WELD-Q Monitor one-click launcher (double-click to run)
rem - If the port is already listening, only opens the browser.
rem - Otherwise starts Streamlit from .venv (the browser opens automatically).
setlocal
cd /d "%~dp0"

rem Port 8510: on this PC port 8501 is used by another Streamlit app.
set "PORT=8510"
set "URL=http://127.0.0.1:%PORT%"

if not exist ".venv\Scripts\python.exe" (
  echo [WELD-Q] .venv not found. Run first:
  echo   python -m venv .venv
  echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
  exit /b 1
)

netstat -ano | findstr /R /C:"127.0.0.1:%PORT% .*LISTENING" /C:"0.0.0.0:%PORT% .*LISTENING" /C:"\[::\]:%PORT% .*LISTENING" >nul
if not errorlevel 1 (
  echo [WELD-Q] Already running on port %PORT% - opening browser.
  start "" "%URL%"
  exit /b 0
)

echo [WELD-Q] Starting WELD-Q Monitor at %URL% ... (close this window to stop)
".venv\Scripts\python.exe" -m streamlit run app\app.py --server.port %PORT% --server.address 127.0.0.1 --server.headless false --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 pause
