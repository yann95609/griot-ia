@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Environnement Python non trouve. Creation en cours...
    python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
echo Demarrage de Griot IA dans votre navigateur...
".venv\Scripts\python.exe" scripts\launch_ui.py
pause
