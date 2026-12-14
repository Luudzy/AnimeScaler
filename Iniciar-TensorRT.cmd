@echo off
setlocal
cd /d "%~dp0"
if not exist "native\.venv-nvidia\Scripts\python.exe" (
  echo TensorRT exige GPU NVIDIA e native\.venv-nvidia com PyTorch CUDA, TensorRT 10.x, spandrel, numpy e aiohttp.
  echo Consulte docs\rtx\GPU-VALIDATION.md para instalar e validar na RTX.
  echo O ambiente ROCm nao sera alterado.
  pause
  exit /b 1
)
set ANIMESCALER_BACKEND=tensorrt
set "ANIMESCALER_TRT_BUILD=0"
if /i "%ANIMESCALER_TRT_PROVIDER%"=="tensorrt_rtx" goto :prepare
"native\.venv-nvidia\Scripts\python.exe" -I native\backend_preflight.py --backend tensorrt
if errorlevel 1 goto :finish
:prepare
"native\.venv-nvidia\Scripts\python.exe" -u -I native\prepare_tensorrt.py %*
if errorlevel 1 goto :finish
"native\.venv-nvidia\Scripts\python.exe" -u -I native\server.py

:finish
set "ANIMESCALER_EXIT_CODE=%errorlevel%"
pause
exit /b %ANIMESCALER_EXIT_CODE%
