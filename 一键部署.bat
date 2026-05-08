@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

REM 固定项目根：拷到 U 盘、改名文件夹后仍以本 bat 所在目录为准
set "AGRI_PROJECT_ROOT=%~dp0"
if "%AGRI_PROJECT_ROOT:~-1%"=="\" set "AGRI_PROJECT_ROOT=%AGRI_PROJECT_ROOT:~0,-1%"

title AgriTwin Portable Deploy
echo [AgriTwin] AGRI_PROJECT_ROOT=%AGRI_PROJECT_ROOT%

REM ---------- Python 虚拟环境与依赖 ----------
set "PYEXE=.venv\Scripts\python.exe"

where uv >nul 2>&1
if not errorlevel 1 (
  echo [AgriTwin] using uv sync ...
  if not exist ".venv\Scripts\python.exe" (
    echo [AgriTwin] Creating venv with uv...
    uv venv --python 3.12 .venv
    if errorlevel 1 (
      echo [AgriTwin] uv venv failed, trying py -3.12 ...
      py -3.12 -m venv .venv
      if errorlevel 1 (
        echo [AgriTwin] ERROR: Failed to create venv with both uv and py -3.12
        goto :pyfail
      )
    )
  )
  echo [AgriTwin] Running uv sync...
  call uv sync
  if errorlevel 1 (
    echo [AgriTwin] ERROR: uv sync failed with error level !errorlevel!
    goto :pyfail
  )
  set "PYEXE=.venv\Scripts\python.exe"
) else (
  echo [AgriTwin] uv not found, using pip + venv ...
  if not exist ".venv\Scripts\python.exe" (
    echo [AgriTwin] Creating venv with py -3.12...
    py -3.12 -m venv .venv 2>nul
    if errorlevel 1 (
      echo [AgriTwin] Trying with python command...
      python -m venv .venv
      if errorlevel 1 (
        echo [AgriTwin] ERROR: cannot create venv. Install Python 3.12 or uv.
        goto :pyfail
      )
    )
  )
  set "PYEXE=.venv\Scripts\python.exe"
  echo [AgriTwin] Installing pip packages...
  call "!PYEXE!" -m pip install -U pip wheel
  if errorlevel 1 (
    echo [AgriTwin] ERROR: pip upgrade failed
    goto :pyfail
  )
  call "!PYEXE!" -m pip install -r backend\requirements.txt httpx==0.28.1
  if errorlevel 1 (
    echo [AgriTwin] ERROR: pip install from requirements.txt failed
    goto :pyfail
  )
)

if not exist "!PYEXE!" (
  echo [AgriTwin] python executable missing.
  goto :pyfail
)

REM ---------- 前端构建 ----------
where npm >nul 2>&1
if errorlevel 1 (
  echo [AgriTwin] npm not in PATH; skip frontend build. Install Node.js LTS if you need UI.
) else (
  pushd frontend
  if exist package-lock.json (
    call npm ci
  ) else (
    call npm install
  )
  if errorlevel 1 (
    popd
    echo [AgriTwin] npm install failed.
    goto :enderr
  )
  call npm run build
  if errorlevel 1 (
    popd
    echo [AgriTwin] npm run build failed.
    goto :enderr
  )
  popd
)

REM ---------- 数据与演示台账预检 ----------
echo [AgriTwin] portable preflight...
call "!PYEXE!" scripts\portable_preflight.py
if errorlevel 1 goto :enderr

echo.
echo [AgriTwin] deploy finished. Run 一键启动平台.bat  ^(same folder^).
goto :endok

:pyfail
echo [AgriTwin] Python dependency step failed.
goto :enderr

:enderr
pause
exit /b 1

:endok
pause
exit /b 0
