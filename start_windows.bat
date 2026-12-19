@echo off
setlocal EnableExtensions
title MELAGRO application
cd /d "%~dp0"

if not exist "%~dp0app.py" goto NOT_EXTRACTED

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_windows.ps1"
set "APP_EXIT_CODE=%ERRORLEVEL%"
if "%APP_EXIT_CODE%"=="0" exit /b 0

echo.
echo The application could not start. Read the error message above.
echo Take a photo of this window if you need help.
echo.
pause
exit /b %APP_EXIT_CODE%

:NOT_EXTRACTED
echo.
echo ERROR: The application was started inside the ZIP archive.
echo Right-click the ZIP, select "Extract All", and run this file from the extracted folder.
echo.
pause
exit /b 1
