@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0..\PTCHTTM.cmd" goto pt_cu
if not exist "%~dp0..\DongBo\lien_ket.py" goto pt_cu
if "%~1"=="" goto pt_chung
if /i "%~1"=="run" goto pt_chung
if /i "%~1"=="kiemtra" goto pt_kiemtra
if not defined TV3_DATA set "TV3_DATA=%LOCALAPPDATA%\PTCHTTM\Chung\data"
if not defined TV3_ASSETS set "TV3_ASSETS=%~dp0..\Task3\assets"
:pt_cu
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "ANONYMIZED_TELEMETRY=False"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
if not defined TV3_GROUP if exist "..\Task1\smart-spam-filter\data\manifest.json" set "TV3_GROUP=%~dp0.."
if not defined TV3_GROUP goto missing
if not defined TV3_DATA set "TV3_DATA=%LOCALAPPDATA%\PTCHTTM\TV4\native"
if not defined TV4_HOME set "TV4_HOME=%LOCALAPPDATA%\PTCHTTM\TV4\deploy"
set "TV3_LOADER=app.team"
set "TV3_UCI=%TV3_GROUP%\Task1\smart-spam-filter\data\raw\sms.zip"
if not exist "%TV3_UCI%" goto missing
set "TV4PY=%~dp0.venv\Scripts\python.exe"
if exist "%TV4PY%" goto ready
set "TV4PY=%TV3_GROUP%\Task3\.venv\Scripts\python.exe"
if exist "%TV4PY%" goto ready
set "TV4PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%TV4PY%" goto missing
:ready
"%TV4PY%" -B -m ops.model_adapter
if errorlevel 1 goto bad
if "%~1"=="" goto open
if /i "%~1"=="run" goto open
if /i "%~1"=="verify" exit /b 0
if /i "%~1"=="ci" goto ci
if /i "%~1"=="proof" goto proof
if /i "%~1"=="test" goto test
if /i "%~1"=="integration" goto integration
if /i "%~1"=="machine" goto machine
if /i "%~1"=="audit" goto audit
echo TV4.cmd [verify / run / ci / proof / test / integration / machine / audit]
exit /b 2
:open
echo API http://127.0.0.1:8000/health - UI http://127.0.0.1:8501
"%TV4PY%" -B -m app.run
if errorlevel 1 goto bad
exit /b 0
:ci
"%TV4PY%" -B -m ops.ci
exit /b %errorlevel%
:proof
"%TV4PY%" -B -m ops.prove_ci
exit /b %errorlevel%
:test
"%TV4PY%" -B -m app.check
exit /b %errorlevel%
:integration
"%TV4PY%" -B -m app.integration
exit /b %errorlevel%
:machine
"%TV4PY%" -B -m ops.preflight
exit /b %errorlevel%
:audit
"%TV4PY%" -B -m ops.audit_models
exit /b %errorlevel%
:missing
echo Thieu du lieu hoac moi truong Python. Kiem tra TV3_GROUP va README.md.
:bad
if "%~1"=="" pause
exit /b 1
:pt_chung
call "%~dp0..\PTCHTTM.cmd"
exit /b %errorlevel%
:pt_kiemtra
call "%~dp0..\PTCHTTM.cmd" kiemtra
exit /b %errorlevel%
