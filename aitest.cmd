@echo off
REM AI Agent 测试 · 启动器（优先使用 D:\PyThon）
setlocal
set "HERE=%~dp0"
set "PY=D:\PyThon\python.exe"
if not exist "%PY%" set "PY=python"
pushd "%HERE%"
"%PY%" -m aitest %*
set "RC=%ERRORLEVEL%"
popd
endlocal
exit /b %RC%
