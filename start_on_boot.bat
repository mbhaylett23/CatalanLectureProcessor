@echo off
setlocal

REM Catalan Lecture Processor supervised start.
REM Intended use: wire this script to Windows Task Scheduler with an explicit
REM environment file or task-level environment, not Startup folder shortcuts.
REM The prior shell:startup mechanism caused an autostart incident on 2026-04-28.

set "PROJECT_DIR=%~dp0"
set "CONDA_ENV=%LECTURE_CONDA_ENV%"
if not defined CONDA_ENV set "CONDA_ENV=catalan-lecture"

if defined IQS_MODE if "%IQS_MODE%"=="1" (
    if "%ALLOW_INSECURE_NO_AUTH%"=="1" (
        echo ERROR: IQS_MODE=1 forbids ALLOW_INSECURE_NO_AUTH=1.
        exit /b 1
    )
    if "%ENABLE_PUBLIC_SHARE%"=="1" (
        echo ERROR: IQS_MODE=1 forbids ENABLE_PUBLIC_SHARE=1.
        exit /b 1
    )
    if "%ENABLE_SELF_SIGNUP%"=="1" (
        echo ERROR: IQS_MODE=1 forbids ENABLE_SELF_SIGNUP=1.
        exit /b 1
    )
    if "%ENABLE_LOCAL_JSON_AUTH%"=="1" (
        echo ERROR: IQS_MODE=1 forbids ENABLE_LOCAL_JSON_AUTH=1.
        exit /b 1
    )
)

set "CONDA_CMD="
for /f "delims=" %%I in ('where conda 2^>nul') do (
    if not defined CONDA_CMD set "CONDA_CMD=%%I"
)

if not defined CONDA_CMD if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" (
    set "CONDA_CMD=%USERPROFILE%\anaconda3\condabin\conda.bat"
)
if not defined CONDA_CMD if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" (
    set "CONDA_CMD=%USERPROFILE%\miniconda3\condabin\conda.bat"
)
if not defined CONDA_CMD (
    echo ERROR: Could not find conda on PATH or under %%USERPROFILE%%\anaconda3/miniconda3.
    exit /b 1
)

cd /d "%PROJECT_DIR%"
if errorlevel 1 (
    echo ERROR: Could not enter project directory "%PROJECT_DIR%".
    exit /b 1
)

call "%CONDA_CMD%" run -n "%CONDA_ENV%" python watchdog.py --once
if errorlevel 1 exit /b 1

start "Catalan Lecture Processor Watchdog" /min cmd /c ""%CONDA_CMD%" run -n "%CONDA_ENV%" python watchdog.py"
exit /b 0
