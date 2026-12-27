@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "AEROCOM_PYTHON="
where py >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%I in ('py -3.10 -c "import sys; print(sys.executable)" 2^>nul') do set "AEROCOM_PYTHON=%%I"
)
if not defined AEROCOM_PYTHON (
    where python >nul 2>&1
    if not errorlevel 1 set "AEROCOM_PYTHON=python"
)
if not defined AEROCOM_PYTHON (
    echo Global Python 3.10 was not found.
    echo See the Python setup steps in README.md.
    pause
    exit /b 1
)

"%AEROCOM_PYTHON%" main.py
set "APP_EXIT_CODE=%ERRORLEVEL%"

if not "%APP_EXIT_CODE%"=="0" (
    echo.
    echo AeroCom exited with code %APP_EXIT_CODE%.
    pause
)

exit /b %APP_EXIT_CODE%
