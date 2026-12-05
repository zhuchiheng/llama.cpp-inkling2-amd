@echo off
rem Stop only the server that listens on the given port (default 8091).
rem stop-qwen4.bat kills every llama-server.exe; that would also kill the
rem baseline on 8090 that may be busy.
setlocal
if "%1"=="" (set "PORT=8091") else (set "PORT=%1")

set "PID="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:"LISTENING" ^| findstr /c:":%PORT% "') do set "PID=%%P"

if not defined PID (
  echo No server listens on port %PORT%.
  exit /b 0
)

echo Stopping pid %PID% on port %PORT% ...
taskkill /f /pid %PID% >nul 2>&1
if errorlevel 1 (echo [error] taskkill failed for pid %PID%) else (echo Stopped.)
endlocal
