@echo off
cd /d "%~dp0backend"
python -m uvicorn app:app --port 8000
