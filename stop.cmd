@echo off
rem ---------------------------------------------------------------------------
rem  Stop whatever run.cmd started.
rem
rem  Kills by listening port rather than by window title, so a server started
rem  by hand in some other terminal is also caught. The 8B model holds ~6 GB of
rem  VRAM until its process exits, which matters if you are about to train.
rem ---------------------------------------------------------------------------
setlocal EnableDelayedExpansion

call :kill_port 8000 API
call :kill_port 3000 UI

echo(
echo  done.
exit /b 0

:kill_port
set "PORT=%~1"
set "LABEL=%~2"
set "FOUND="
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:"LISTENING" ^| findstr /r /c:":%PORT% "') do (
    if not "%%p"=="0" (
        if not defined FOUND (
            echo  [*] stopping %LABEL% on port %PORT% ^(pid %%p^)
            taskkill /f /t /pid %%p >nul 2>&1
            set "FOUND=1"
        )
    )
)
if not defined FOUND echo  [=] nothing listening on port %PORT% ^(%LABEL%^)
exit /b 0
