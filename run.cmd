@echo off
rem ---------------------------------------------------------------------------
rem  Medicine Prescription Engine - start the whole application.
rem
rem      run.cmd            start the API and the UI, then open the browser
rem      run.cmd --api      API only (use the Swagger docs, no frontend)
rem      run.cmd --check    report readiness and exit, start nothing
rem
rem  Each server gets its own window so its log stays readable. stop.cmd closes
rem  them. Starting the API first is not cosmetic: the frontend polls /health
rem  and shows "API offline" until it answers.
rem ---------------------------------------------------------------------------
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PY=venv\Scripts\python.exe"
rem Ports are overridable, because 8000 is popular and something else may
rem already own it. The `local-dev.gpushare` VS Code extension, for one, polls
rem http://localhost:8000/api/{status,nodes,jobs,billing/balance} on a loop and
rem fills this server's log with 404s.
rem
rem     set MPE_API_PORT=8010 && run.cmd
rem
rem The frontend follows via NEXT_PUBLIC_API_BASE, set below.
if not defined MPE_API_PORT set "MPE_API_PORT=8000"
if not defined MPE_UI_PORT set "MPE_UI_PORT=3000"
set "API_PORT=%MPE_API_PORT%"
set "UI_PORT=%MPE_UI_PORT%"
set "API_URL=http://127.0.0.1:%API_PORT%"
set "NEXT_PUBLIC_API_BASE=%API_URL%"

echo(
echo  Medicine Prescription Engine
echo  ---------------------------------------------------

if /i "%~1"=="--check" goto :check

if not exist "%PY%" (
    echo  [X] no virtualenv at %PY%
    echo      create one:  python -m venv venv
    echo      then:        pip install -r requirements.txt
    exit /b 1
)

rem An empty node_modules is the usual first-run failure, and the committed
rem lockfile has been out of date before, so install rather than assume.
if not exist "frontend\node_modules" (
    if /i not "%~1"=="--api" (
        echo  [*] installing frontend dependencies, first run only ...
        pushd frontend
        call npm install
        if errorlevel 1 (
            popd
            echo  [X] npm install failed
            exit /b 1
        )
        popd
    )
)

rem Reuse an API that is already listening instead of fighting it for the port.
rem --probe rather than curl: curl exits 0 on a 404 too, so a *different* app
rem holding port 8000 would be mistaken for ours and we would never start.
"%PY%" scripts\health_check.py --url "%API_URL%" --probe
if not errorlevel 1 (
    echo  [=] API already running on port %API_PORT%
    goto :api_ready
)

echo  [*] starting API on port %API_PORT% ...
start "MPE API" cmd /k ""%PY%" -m uvicorn src.api.main:app --port %API_PORT%"

echo  [*] waiting for the API ...
"%PY%" scripts\health_check.py --url "%API_URL%" --wait 120
if errorlevel 1 (
    echo  [X] API did not come up - read the "MPE API" window
    exit /b 1
)
goto :ui

:api_ready
"%PY%" scripts\health_check.py --url "%API_URL%"

:ui
if /i "%~1"=="--api" (
    echo(
    echo  API only.  %API_URL%/docs
    exit /b 0
)

curl -s -o nul "http://localhost:%UI_PORT%" 2>nul
if not errorlevel 1 (
    echo  [=] UI already running on port %UI_PORT%
) else (
    echo  [*] starting UI on port %UI_PORT% ...
    rem NEXT_PUBLIC_API_BASE is inherited by the child, so a moved API port is
    rem picked up by the frontend with no source change.
    start "MPE UI" cmd /k "cd /d "%~dp0frontend" && set NEXT_PUBLIC_API_BASE=%API_URL% && npm run dev -- --port %UI_PORT%"
)

echo(
echo  ---------------------------------------------------
echo   UI    http://localhost:%UI_PORT%
echo   API   %API_URL%/docs
echo(
echo   The first chat message loads the 8B model (~30 s).
echo   Afterwards an answer takes 13-18 s.
echo(
echo   stop.cmd closes both.
echo  ---------------------------------------------------

rem Give Next.js a moment to bind before the browser asks for the page.
rem `ping` rather than `timeout`: timeout aborts with "Input redirection is not
rem supported" whenever stdin is not a console, which is any CI or piped run.
ping -n 7 127.0.0.1 >nul 2>&1
start "" "http://localhost:%UI_PORT%"
exit /b 0

:check
if not exist "%PY%" (
    echo  [X] no virtualenv at %PY%
    exit /b 1
)
"%PY%" scripts\health_check.py --url "%API_URL%"
exit /b %errorlevel%
