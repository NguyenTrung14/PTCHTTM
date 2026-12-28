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
if not defined TV3_GROUP if exist "..\Task1\smart-spam-filter\data\manifest.json" set "TV3_GROUP=%~dp0.."
if not defined TV3_DATA set "TV3_DATA=%LOCALAPPDATA%\PTCHTTM\TV3\data"
set "TV3PY=%~dp0.venv\Scripts\python.exe"
if exist "%TV3PY%" goto ready
set "TV3PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%TV3PY%" goto missing
:ready
if /i "%~1"=="test" goto tests
if /i "%~1"=="integration" goto integrated
if /i "%~1"=="check" goto check
if /i "%~1"=="index" goto index
if not "%~1"=="" goto usage
echo Mo http://127.0.0.1:8501 sau khi dich vu san sang. Dung bang Ctrl+C.
"%TV3PY%" -B -m app.run
if errorlevel 1 pause
exit /b
:check
"%TV3PY%" -B -m app.run --check
exit /b
:tests
"%TV3PY%" -B -m app.check
exit /b
:integrated
"%TV3PY%" -B -m app.integration
exit /b
:index
"%TV3PY%" -B -m app.retrieval
exit /b
:missing
echo Can cai .venv theo README.md truoc khi chay.
pause
exit /b 1
:usage
echo TV3.cmd [check ^| test ^| integration ^| index]
exit /b 2
:pt_chung
call "%~dp0..\PTCHTTM.cmd"
exit /b %errorlevel%
:pt_kiemtra
call "%~dp0..\PTCHTTM.cmd" kiemtra
exit /b %errorlevel%
