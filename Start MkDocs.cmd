@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
echo Starting MkDocs Guide...
echo Keep this window open. Press Ctrl+C to stop the app.
".venv\Scripts\python.exe" local_start.py
if errorlevel 1 pause

