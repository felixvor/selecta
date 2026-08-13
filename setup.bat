@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================
echo  SELECTA setup (one-time, needs internet)
echo ============================================
echo.

where wsl.exe >nul 2>&1
if errorlevel 1 (
    echo WSL was not found on this PC.
    echo.
    echo Fix ^(open PowerShell as Administrator and run^):
    echo     wsl --install -d Ubuntu
    echo Then RESTART Windows, open the new "Ubuntu" app once from the Start
    echo menu to create a Linux username/password, and run this setup.bat
    echo again.
    echo.
    pause
    exit /b 1
)

wsl.exe -e true >nul 2>&1
if errorlevel 1 (
    echo WSL is installed but not ready yet ^(normal right after installing
    echo it for the first time^).
    echo.
    echo Fix:
    echo   1. If you just installed WSL: restart Windows.
    echo   2. Open "Ubuntu" from the Start menu once and create a Linux
    echo      username/password when it asks.
    echo   3. Run this setup.bat again.
    echo.
    pause
    exit /b 1
)

echo WSL is up. Running the Linux-side setup now
echo ^(installs packages and downloads ~50 MB of models, can take a while
echo the first time^) ...
echo.

wsl.exe -e bash setup.sh
if errorlevel 1 (
    echo.
    echo ============================================
    echo  Setup did NOT finish successfully.
    echo  Read the messages above, fix what it points to,
    echo  then run this setup.bat again.
    echo ============================================
    pause
    exit /b 1
)

echo.
echo ============================================
echo  Setup complete. Use startup.bat from now on
echo  ^(that one works fully offline^).
echo ============================================
pause
