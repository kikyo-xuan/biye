@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title AgriTwin Portable Packager

echo [AgriTwin] building portable package...
echo [AgriTwin] note: release zip excludes .venv and node_modules — recipients run 一键部署.bat once.
call :run_python scripts\build_portable_package.py
if errorlevel 1 goto :error

echo.
echo [AgriTwin] package created in output\release
pause
exit /b 0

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
echo [AgriTwin] package build failed.
pause
exit /b 1
