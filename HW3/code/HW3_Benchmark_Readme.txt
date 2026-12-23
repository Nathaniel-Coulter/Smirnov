HW3   |   Monte Carlo benchmark for European calls
===================================================
Unzip the archive into C:\Users\hocke\Desktop\quant_portfolio_scaffold\smirnov_hw
The files belong in src. Logs go to the sibling outputs directory.

Windows PowerShell
------------------
Set-Location 'C:\Users\hocke\Desktop\quant_portfolio_scaffold\smirnov_hw\src'
g++ --version
nvidia-smi

The current MinGW compiler is enough. The C++ GPU backend uses the same
NVIDIA OpenCL driver as the existing HW3_Parallel.cpp. Python CPU requires
NumPy. Python GPU uses CUDA via CuPy. If these are installed in the active
Python environment, skip the environment setup and go to Run.

Optional isolated environment for Python 3.11 or 3.12
-----------------------------------------------------
python -m venv ..\.hw3env
& ..\.hw3env\Scripts\python.exe -m pip install --upgrade pip

Use ONE matching CuPy package. For a CUDA 13.x driver and toolkit use
& ..\.hw3env\Scripts\python.exe -m pip install numpy "cupy-cuda13x[ctk]"

For a CUDA 12.x setup use this command instead
& ..\.hw3env\Scripts\python.exe -m pip install numpy "cupy-cuda12x[ctk]"

The [ctk] extra includes NVIDIA toolkit components. If a compatible toolkit
is installed locally, omitting [ctk] can save downloads. A working NVIDIA
driver is required. Do not install multiple CuPy packages in one environment.
https://docs.cupy.dev/en/stable/install.html

Run
---
.\Run_HW3.cmd quick
.\Run_HW3.cmd

The launcher prefers ..\.hw3env\Scripts\python.exe if present. Otherwise it uses
python from PATH. It compiles the C++ file once per launcher invocation.
Quick runs use 60,000 paths and one timed repetition. The full suite runs
10 million paths three times per configuration. Select just one mode with
.\Run_HW3.cmd cpu
.\Run_HW3.cmd gpu
.\Run_HW3.cmd hybrid

Full suite = 2 languages x 2 methods x 3 hardware modes x 3 repeats = 36 timings.
The launcher uses 13 CPU threads or 15 hybrid threads. To change these, edit
CPU and HYBRID at the top of Run_HW3.cmd. No progress printing is done inside
a timed run. Each run announces its start and prints elapsed time at the end.
The C++ executable is hw3_direct.exe. It leaves mc.exe and mc10.exe intact.

Individual runs from src
------------------------
g++ -O3 -march=native -std=c++17 -pthread HW3_Terminal.cpp -o hw3_direct.exe
.\hw3_direct.exe --gpu
.\hw3_direct.exe --cpu --threads 13 --steps 250
.\hw3_direct.exe --hybrid --threads 15

$py = if (Test-Path ..\.hw3env\Scripts\python.exe) { '..\.hw3env\Scripts\python.exe' } else { 'python' }
& $py .\HW3_250step.py --cpu --threads 13
& $py .\HW3_250step.py --gpu
& $py .\HW3_Terminal.py --gpu
& $py .\HW3_Terminal.py --hybrid --threads 15 --cpu-share 0.02

All three programs default to CPU, 10 workers, 3 repeats, and 10 million paths.
Use --repeat 1 for a single run or --quick --repeat 1 for a short test.
The Python files differ only in their configured step count and docstring.
C++ defaults to direct terminal sampling. Use --steps 250 for the path version.
GPU or hybrid mode fails visibly if the GPU checks fail. It never falls back
silently to the CPU. Python --device 0 selects the first CUDA device.

Method
------
S0 = 50, r = 0.04, sigma = 0.20, T = 1, no dividend, K in {50,51}.
Price = exp(-r T) times the sample mean of max(S_T - K, 0).
250 steps use 250 normal shocks and 250 exact GBM transitions per path.
1 step samples S_T = 50 exp(0.02 + 0.20 Z), Z standard normal. This has
the same terminal distribution, so no time-grid bias is removed. Path
information is lost. Use the 250-step experiment for the homework requirement
and label the direct estimator as an extension for terminal-only payoffs.

C++ CPU, C++ OpenCL and Python CUDA use Philox4x32-10 plus Box-Muller.
NumPy CPU uses PCG64 streams assigned by chunk. Equal seed numbers do not
imply matching paths across generators or methods. Compare prices against
Black-Scholes using the reported uncertainty. Python uses a fixed 2% CPU
share in hybrid mode by default. C++ schedules blocks dynamically. GPU
modes include terminal-price transfers and host payoff reductions.
The GPU tests check against CPU reference values before timing.

Measurement and figure data
---------------------------
The warm-up includes a 60,000-path run. Setup and warm-up are recorded once
per invocation, repeated as metadata across its rows. Python imports and
compilation of the C++ executable are excluded. Timers cover RNG, stock
updates, transfers, and aggregation of discounted payoffs. C++ launches
workers for each run. Python reuses its warmed thread pool. CUDA transfers
block and CUDA work is synchronized. CSV writes occur after timing all runs.

*_timing.csv has one row per trial. Use median wall_seconds by language,
mode, steps and threads. Keep total_paths = 10000000. Paths_per_second
measures throughput. Compute speedup within each language and mode as
median(250-step time) / median(direct time). Show the three raw times or
their range. These timings compare implementations, including their
libraries, random generators and scheduling. They do not isolate language
performance. Use the same AC power, power profile and background workload.

*_prices.csv has two strikes at 20k, 40k, 60k and 10M paths. It records
standard errors and approximate 95% confidence limits. The checkpoints
are nested. Timing repeats reuse seed 2026, so they are not independent
samples. Use run 1 for an error figure and all trials for timing figures.
Join files by session and run. Never sum times across strike rows.
All files get unique session names. Earlier output files are preserved.
