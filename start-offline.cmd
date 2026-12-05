@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
python -m eeg_agent.offline %*
if errorlevel 1 pause
