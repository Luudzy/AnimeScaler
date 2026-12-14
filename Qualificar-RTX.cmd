@echo off
setlocal
cd /d "%~dp0"
set "PY=native\.venv-nvidia\Scripts\python.exe"
if not exist "%PY%" exit /b 1
set "DURATION=%~1"
if not defined DURATION set "DURATION=30"
set "MODEL=%~2"
if not defined MODEL set "MODEL=adore"
set "SHAPE=%~3"
if not defined SHAPE set "SHAPE=640x360"
set "REPORT=diagnostics\rtx-%RANDOM%-%RANDOM%.json"
"%PY%" -I native\prepare_tensorrt.py --model "%MODEL%" --shape "%SHAPE%" || exit /b 1
"%PY%" -I native\qualify_rtx.py --model "%MODEL%" --shape "%SHAPE%" --seconds "%DURATION%" --compare-graphs --report "%REPORT%"
exit /b %errorlevel%
