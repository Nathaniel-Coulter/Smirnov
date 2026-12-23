@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist "..\.hw3env\Scripts\python.exe" set "PY=..\.hw3env\Scripts\python.exe"
if exist "..\.hw4env\Scripts\python.exe" set "PY=..\.hw4env\Scripts\python.exe"
if exist "..\..\.venv\Scripts\python.exe" set "PY=..\..\.venv\Scripts\python.exe"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "PY=%VIRTUAL_ENV%\Scripts\python.exe"
"%PY%" -u run_hw4.py %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo Some work did not finish. Check the messages above and the environment JSON in outputs.
popd
exit /b %RC%

