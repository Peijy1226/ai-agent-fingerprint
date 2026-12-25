@echo off
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "HERE=%~dp0"
set "PY=D:\PyThon\python.exe"
if not exist "%PY%" set "PY=python"
pushd "%HERE%"

if not "%~1"=="" goto run

echo ======================================================
echo   AI Agent Test  -  model fingerprint checker
echo ======================================================
echo.
echo Run a test:
echo   aitest -u https://your-relay/v1 -k sk-xxx -m gpt-4o
echo.
echo No key? Try the built-in mock relay:
echo   aitest --mock honest
echo.
"%PY%" -m aitest --help
echo.
cmd /k
goto :eof

:run
"%PY%" -m aitest %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
