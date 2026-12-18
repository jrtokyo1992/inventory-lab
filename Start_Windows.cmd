@echo off
cd /d "%~dp0"
python -c "import sys; assert sys.version_info >= (3,10)" >nul 2>&1
if errorlevel 1 (
  echo Install Python 3.12 with PATH enabled and reopen this file.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if errorlevel 1 goto problem
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto problem
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost
if errorlevel 1 goto problem
exit /b
:problem
echo Setup or startup failed. Check the messages above.
pause
exit /b 1
