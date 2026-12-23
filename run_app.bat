@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing Python environment. See README.md
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m streamlit run src/app/main.py --server.headless=false
if errorlevel 1 pause
