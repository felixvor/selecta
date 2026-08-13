@echo off
cd /d "%~dp0"
wsl.exe -e bash startup.sh %*
if errorlevel 1 (
    echo.
    echo SELECTA could not start - see the message above.
    echo If this is the first time on this PC, run setup.bat first.
    pause
)
