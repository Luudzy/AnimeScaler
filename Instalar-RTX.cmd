@echo off
setlocal
cd /d "%~dp0"
set "PY=native\.venv-nvidia\Scripts\python.exe"
if not exist "%PY%" (
  py -3.10 -m venv native\.venv-nvidia || exit /b 1
)
"%PY%" -I -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 || exit /b 1
"%PY%" -I -m pip install -r native\requirements-native-host.lock -r native\requirements-model-prep.lock pillow tensorrt-cu12==10.13.3.9 || exit /b 1
"%PY%" -I -m pip check || exit /b 1
"%PY%" -I native\prepare_tensorrt.py --probe || exit /b 1
set "PYTHON=%CD%\%PY%"
set "PATH=%CD%\native\.venv-nvidia\Scripts;%PATH%"
call npm ci || exit /b 1
call npm run setup:runtime || exit /b 1
"%PY%" -I scripts\fetch-animejanai.py || exit /b 1
call npm run setup:models || exit /b 1
call npm run setup:fp16 || exit /b 1
"%PY%" -I native\prepare_tensorrt.py
exit /b %errorlevel%
