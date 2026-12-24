@echo off
cd /d "%~dp0"
python scripts\generate_unseen_demo.py --sessions-per-scenario 3
pause
