@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist "..\.hw3env\Scripts\python.exe" set "PY=..\.hw3env\Scripts\python.exe"
set "CPU=13"
set "HYBRID=15"
set "REPS=3"
set "EXTRA="
set "MODES=gpu hybrid cpu"
if /i "%~1"=="quick" set "EXTRA=--quick"
if /i "%~1"=="quick" set "REPS=1"
if /i "%~1"=="cpu" set "MODES=cpu"
if /i "%~1"=="gpu" set "MODES=gpu"
if /i "%~1"=="hybrid" set "MODES=hybrid"
if not exist "..\outputs" mkdir "..\outputs"
if errorlevel 1 goto fail
echo Compiling HW3_Terminal.cpp
g++ -O3 -march=native -std=c++17 -pthread HW3_Terminal.cpp -o hw3_direct.exe
if errorlevel 1 goto fail
"%PY%" -c "import numpy; print('NumPy',numpy.__version__)"
if errorlevel 1 goto fail
if /i "%MODES%"=="cpu" goto ready
"%PY%" -c "import cupy as cp; print('CuPy',cp.__version__); print('CUDA devices',cp.cuda.runtime.getDeviceCount()); assert cp.cuda.runtime.getDeviceCount() > 0"
if errorlevel 1 goto fail
:ready
for %%M in (%MODES%) do (
    call :runmode %%M
    if errorlevel 1 goto fail
)
echo Finished. See the CSV files in the outputs folder next to src.
popd
exit /b 0

:runmode
set "T=%CPU%"
if /i "%1"=="hybrid" set "T=%HYBRID%"
echo.
echo Running %1 tests
set "OPTS=--%1 --threads %T% --repeat %REPS% --out ..\outputs %EXTRA%"
.\hw3_direct.exe %OPTS% --steps 1
if errorlevel 1 exit /b 1
.\hw3_direct.exe %OPTS% --steps 250
if errorlevel 1 exit /b 1
"%PY%" HW3_Terminal.py %OPTS%
if errorlevel 1 exit /b 1
"%PY%" HW3_250step.py %OPTS%
if errorlevel 1 exit /b 1
exit /b 0

:fail
echo A command failed. See the error above. CPU-only runs do not need CuPy.
popd
exit /b 1
