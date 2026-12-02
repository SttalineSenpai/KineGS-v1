@echo off
@rem Copyright (c) 2026 KineGS contributors
@rem Use and redistribution terms are in LICENSE.
setlocal
pushd "%~dp0" || exit /b 1
set "MKL_THREADING_LAYER=SEQUENTIAL"
set "PY=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -B -m kinegs %*
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%
