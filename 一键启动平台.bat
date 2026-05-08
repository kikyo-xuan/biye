@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

REM 与 scripts 中 Python 一致：任意盘符路径下以本目录为项目根
set "AGRI_PROJECT_ROOT=%~dp0"
if "%AGRI_PROJECT_ROOT:~-1%"=="\" set "AGRI_PROJECT_ROOT=%AGRI_PROJECT_ROOT:~0,-1%"

title AgriTwin Portable Launcher

set "PORT=%AGRIWEB_PORT%"
if "%PORT%"=="" set "PORT=8000"

REM ---- Portable / security-related env (optional) ----
REM Data dirs default to backend\data, backend\uploads, backend\results — override if whole folder moves:
REM set AGRI_DATA_DIR=%~dp0backend\data
REM set AGRI_UPLOAD_DIR=%~dp0backend\uploads
REM set AGRI_RESULTS_DIR=%~dp0backend\results
REM set AGRI_FRONTEND_DIST=%~dp0frontend\dist
REM CORS: comma-separated origins, or omit for "*" (Bearer API does not need cookies):
REM set AGRI_CORS_ORIGINS=http://127.0.0.1:8000,http://localhost:8000
REM Upload cap (MiB per file, default 8192):
REM set AGRI_MAX_UPLOAD_MB=8192
REM Admin register 597 raster: extra trusted roots (semicolon-separated), or AGRI_RELAX_RASTER_PATH_GUARD=1 for lab only
REM set AGRI_ALLOWED_RASTER_ROOTS=D:\field_data
REM set AGRI_RELAX_RASTER_PATH_GUARD=1

echo [AgriTwin] portable preflight...
call :run_python scripts\portable_preflight.py
if errorlevel 1 goto :error

if "%AGRIWEB_SKIP_BROWSER%"=="" (
  echo [AgriTwin] browser will open after ~40s when service is ready; if page fails, refresh or open http://127.0.0.1:%PORT%/ manually.
  start "" cmd /c "timeout /t 40 /nobreak >nul & start http://127.0.0.1:%PORT%/"
)

echo [AgriTwin] starting web server on port %PORT% ...
call :run_python scripts\start_web.py --host 127.0.0.1 --port %PORT%
goto :end

:run_python
if exist ".venv\Scripts\python.exe" (
  ".\.venv\Scripts\python.exe" %*
  exit /b %errorlevel%
)
where py >nul 2>nul
if not errorlevel 1 (
  py -3.12 %*
  exit /b %errorlevel%
)
python %*
exit /b %errorlevel%

:error
echo.
echo [AgriTwin] start failed.
pause
exit /b 1

:end
pause
