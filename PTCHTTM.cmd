@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONSAFEPATH=1"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "ANONYMIZED_TELEMETRY=False"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "PTPY=%~dp0.venv\Scripts\python.exe"
if exist "%PTPY%" goto ready
set "PTPY=%~dp0Task4\.venv\Scripts\python.exe"
if exist "%PTPY%" goto ready
set "PTPY=%~dp0Task3\.venv\Scripts\python.exe"
if exist "%PTPY%" goto ready
set "PTPY=python"
:ready
"%PTPY%" -B -u "%~dp0DongBo\lien_ket.py" %*
set "RETURN_CODE=%errorlevel%"
if not "%RETURN_CODE%"=="0" if "%~1"=="" pause
exit /b %RETURN_CODE%
