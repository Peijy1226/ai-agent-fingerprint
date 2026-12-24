@echo off
REM AI Agent Fingerprint Tester launcher
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "HERE=%~dp0"
set "PY=D:\PyThon\python.exe"
if not exist "%PY%" set "PY=python"
pushd "%HERE%"
"%PY%" -m aitest %*
set "RC=%ERRORLEVEL%"
popd
endlocal
exit /b %RC%
