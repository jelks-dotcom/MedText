@echo off
REM Double-click this file to open the MedText desktop app.
cd /d "%~dp0"
python desktop_app.py
if errorlevel 1 pause
