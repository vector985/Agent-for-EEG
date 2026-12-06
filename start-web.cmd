@echo off
setlocal
cd /d "%~dp0"
python -c "import flask, numpy, scipy, mne, matplotlib, pydantic, pyedflib, filelock, dotenv, openpyxl, docx" >nul 2>&1
if errorlevel 1 (
    echo Install Python dependencies first: python -m pip install -e ".[web]"
    pause
    exit /b 1
)
call npm run build
if errorlevel 1 (
    echo The web build requires Node.js 22.15 or later.
    pause
    exit /b 1
)
cd /d "%~dp0src"
echo Keep this window open while using http://127.0.0.1:8765/
python -m eeg_agent.web --run-dir "%~dp0runs\web"
if errorlevel 1 pause
