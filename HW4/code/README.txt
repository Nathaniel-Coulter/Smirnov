MATH G5010   |   Homework 4, Question 1   |   Windows x64

Run from PowerShell
-------------------
Extract the ZIP into smirnov_hw. The archive already contains src.
From quant_portfolio_scaffold, with your usual environment active, run

    .\smirnov_hw\src\Run_HW4.cmd

From smirnov_hw\src the command is .\Run_HW4.cmd
Do not launch two copies simultaneously. The launcher compiles C++ itself.
The default is the full study. All outputs go directly in smirnov_hw\outputs.
A new timestamp protects each previous run. No administrator access is needed.

Requirements
------------
Use the 64-bit g++ and Python environments from HW3. The CPU path needs
Python 3.10+ and NumPy. Matplotlib produces the plot. SciPy is optional.
For the NVIDIA runs, C++ loads OpenCL from the installed driver. Python
uses CuPy RawKernel and its working CUDA runtime. No nvcc or Visual Studio
is needed by the launcher. Nothing is installed automatically.

The runner checks the active interpreter and the .venv, .hw3env and .hw4env
folders inside smirnov_hw and its parent. Plotting and CuPy may use different
interpreters. Leave your working HW3 environment unchanged if all checks pass.
If packages are missing in your active environment, install just the missing
ones. For example, python -m pip install numpy matplotlib scipy
For CUDA, reuse your working HW3 CuPy environment. Avoid installing multiple
CuPy variants in the same environment.

If a device is unavailable, the launcher continues with usable configurations,
writes a PARTIAL archive and exits with a nonzero status. Inspect environment.json
and the GPU logs. After fixing GPU support you can run just the GPU and hybrid
tests with .\Run_HW4.cmd gpu and keep both archives. A GPU preflight includes
an actual kernel launch and a pathwise comparison with 128 C++ pairs per method.
For a stable comparison, keep power and clock settings fixed during a run.

Optional commands from src
--------------------------
    .\Run_HW4.cmd quick
    .\Run_HW4.cmd cpu
    .\Run_HW4.cmd gpu
    .\Run_HW4.cmd full --fixed-seed
    .\Run_HW4.cmd full --workers 13 --hybrid-workers 15 --reps 3 --label "stock"

Quick uses 20,000 pricing paths and one repeat. It is for diagnostics only.
CPU runs serial and multithreaded CPU. GPU runs GPU-only and hybrid.
Full defaults to seeds 2026, 2027, 2028, reused across configurations for
matching comparisons. --fixed-seed repeats 2026 for HW3-style timing only.
Each full run already contains all three repetitions. The optional label is
a note, not an instruction to change the machine's power or clock settings.

What to send back
-----------------
Send the timestamped HW4_full_..._results.zip in outputs. It includes the
following files from that invocation, including partial data if a test fails.

  paths.pdf / paths.png    The Question 1(a) printout with all 5,000 paths.
  paths.npz                Stock array of shape (5000,251) and time vector.
  path_summary.csv         Mean and pointwise percentiles on each date.
  model.json               Equation, analytical price and control slopes.
  timings.csv              One row per timed simulation, including seconds,
                           milliseconds, throughput, setup and warm-up.
  prices.csv               Plain and control estimates from each run, SE,
                           95% interval, z score and variance-time efficiency.
  summary.csv              Runtime medians, sample variances, errors and RMSE.
  convergence.csv          Coupled grid study at 5,10,25,50,125,250,500 steps.
  environment.json         Versions, settings, errors and completion counts.
  *_gpu_check.log          GPU preflight information where available.

Question 1(b,c) baseline
------------------------
Use mode=serial, method=Euler, estimator=plain for the main comparison.
The rows for Python and C++ both use a million paths and 250 updates each.
The console lists the median elapsed time in seconds and total milliseconds.
Use the per-run rows to quote individual valuations and timings. The other
methods, hardware comparisons and variance reductions are extensions.

Default design
--------------
2 languages x 4 execution modes x 3 methods x 2 sampling schemes x 3 repeats
= 144 timed simulations. Each produces 2 estimator rows, for 288 price records.
This means 144 timings, not 288 independent experiments. The code runs modes
sequentially. Only a hybrid trial runs CPU and GPU work together.

Serial uses one simulation worker. CPU uses 13. GPU uses OpenCL in C++ and
CUDA in Python. Hybrid uses 15 CPU workers assigned 10% of the paths and sends
90% to the GPU. This fixed split is for reproducibility and may not be optimal.
The code uses double precision throughout. C++ and both GPU kernels use the
same path-indexed Philox4x32-10 generator and Box-Muller normals. NumPy uses
PCG64 in deterministic streams. The Python hybrid combines both generators.
Using the same seed does not make PCG64 and Philox pathwise identical.

Each backend invocation records setup once. This value is repeated in its
rows. Warm-up is recorded once per method and sampling scheme. Do not sum
these repeated columns. Wall time covers random generation, simulation, host
transfers and reduction to sufficient statistics, including worker scheduling.
Compilation, process startup, pilots, warm-up, formatting, constant-time scalar
postprocessing and file writes are outside those timers. Control variates
reuse the timed sufficient statistics. No separate CV timing is claimed.

Model and implementation
------------------------
dS = .03*S dt + .20*S^.8 dW, S0=100, T=1, K=100, no dividends.
The coefficient .20 gives an initial proportional volatility of about 7.96%.
The risk-neutral price is the average of exp(-.03)*max(S_T-100,0).
studies.py creates the full Euler-Maruyama paths. cev.py implements Python
pricing. cev.cpp and cev_core.h jointly implement C++ pricing. cev_core.h is
also compiled by the GPU backends. Keep these files together. run_hw4.py
organizes the runs and postprocessing. Generated hw4_probe.csv and the local
executable in src are scratch files replaced on each launch.

Euler and Milstein use dt=1/250 and absorb at zero. The Milstein increment
adds .5*a*sigma^2*S^(2a-1)*(Z^2-1)*dt. The exact method uses the terminal law
only. For a=0.8 and sigma=0.2 set b=1-a=.2, v=b*sigma=.04, D=exp(-r*T),
u=(1-exp(-2*b*r*T))/(2*b*r), x=S0^(2*b)/(v^2*u), y=(K*D)^(2*b)/(v^2*u).
The benchmark call is S0*SF(y;7,x)-K*D*CDF(x;5,y), where the functions are
noncentral chi-square probabilities, with arguments threshold, df and
noncentrality. At these inputs it equals 4.8257831865769.

Exact sampler derivation
------------------------
Transform the discounted stock to a squared Bessel process of dimension
2-1/b=-3 with absorption at zero and time change u. Draw seven independent
standard normals. Set H=x-sum(Z_i^2, i=1..5). Return zero if H<=0. Otherwise
Q=(sqrt(H)+Z_6)^2+Z_7^2 and S_T=(S0/D)*(Q/x)^2.5. The Philox kernels generate
two blocks of four normals and discard the last unused one.

To verify the mixing identity, write L=x/2 and G=(x-H)/2 ~ Gamma(5/2,1).
For G<L the law of Q/2 given G is Gamma(J+1,1), J ~ Poisson(L-G).
Integrating over 0<G<L gives weight exp(-L)*L^(j+5/2)/Gamma(j+7/2)
for component j. These are the series weights of the absorbed squared
Bessel transition density. The remaining mass P(G>=L) goes to zero.
This is a marginal sampling identity. It does not reconstruct intermediate paths.
For background see Makarov and Glew, Exact Simulation of Bessel Diffusions,
sections 3.3 and 4.2, https://arxiv.org/abs/0910.4177 and Choi and Wu,
The equivalent CEV volatility of the SABR model, https://arxiv.org/abs/1911.13123.

Uncertainty and convergence
---------------------------
AV negates the shocks. A pair counts as one independent observation. The
paired run uses 500,000 pairs, hence one million terminal values. Standard
errors use sample variances of pair averages. CV uses discounted stock as
a control. Slopes are frozen from a separate pilot of 32,768 pairs per method.
The exact target is S0. Grid schemes use S0*exp(-rT)*(1+r*dt)^250 to avoid
silently correcting the drift bias. That identity assumes no clipping. A
clipped grid observation flags the run for review. Its probability is
negligible at these parameters. For exact sampling, zero is part of the law.

The reported 95% intervals measure sampling uncertainty. They do not include
grid bias. Efficiency is 1/(SE^2 * wall_seconds). For independent seeds the
summary also uses empirical MSE vs the analytical value, and reports
1/(MSE * median_seconds). Three seeds give a noisy MSE. Fixed-seed runs omit
that calculation. Treat estimates that share paths or seeds as dependent.

The separate convergence experiment uses 100,000 paths. It aggregates a
common 500-step Brownian grid into each coarser grid. The RMS stock-price
difference and paired discounted payoff gap use 500-step Milstein as a
numerical reference. The analytical call remains the benchmark for prices.
A single signed price error includes Monte Carlo noise and cannot establish
the order of weak convergence.

