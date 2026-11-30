@echo off
cd /d "%~dp0"
echo Starting DRISHTI-Bn demo. Loading the models takes about 2 minutes; the browser opens when ready.
venv\Scripts\python app.py
pause
