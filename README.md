<h1 align="center">Page Dedicated To:</h1>

<p align="center">
  <img src="./hs.png" alt="Dedication" width="400">
</p>

## MATH W5010 · Introduction to Mathematics of Finance

**Nathaniel Coulter** · Columbia University · Fall 2026  
Instructor · Dr. Mikhail Smirnov

[Final project](#final-project) · [Homework](#homework) · [Repository tree](#repository-tree) · [Bloomberg certificates](#bloomberg-certificates)

## Final project

### [ShockFM](./Final%20Project) · Tokenizing Market Microstructure for Latent Shock Discovery

The rule-based system that placed the trades I showed in class waits for a price move before checking its rules. **What if most of the offers disappear and the price barely moves?**

I built ShockFM to study events that a price trigger might miss. I trained a Transformer on E-mini S&P 500 futures data and compared the moments it flagged with those selected by price rules and statistical detectors.

**[Written report](./Final%20Project/ShockFM%20Written%20Report.pdf)** · [Presentation slides](./Final%20Project/Presentation1.pdf) · [Full research paper](./Final%20Project/ShockFM%20Tokenizing%20Market%20Microstructure%20for%20Latent%20Shock%20Discovery%20Learned%20Versus%20Feature-Engineered%20Representations%20in%20Equity-Index%20Derivatives%20%28Nathaniel%20Coulter%29.pdf)

The report follows one rule from LightGBM and SHAP analysis through portfolio selection to a recorded trade. The paper covers the full ShockFM study, including the 252-date extension.

| Project folder | What’s inside |
| --- | --- |
| [ShockFM Models](./Final%20Project/Code/ShockFM%20Models) | Sequence construction, tokenization, the [Transformer](./Final%20Project/Code/ShockFM%20Models/shockfm_model.py), training and scoring. |
| [Analysis Scripts](./Final%20Project/Code/Analysis%20Scripts) | Pilot summaries, detector comparisons, representation tests, holdout evaluation and the [252-date extension](./Final%20Project/Code/Analysis%20Scripts/evaluate_shockfm_canonical01_extension252_v1_1.py). |
| [Outputs](./Final%20Project/Code/Outputs) | Saved experiment results, including [Pilot03 holdout metrics](./Final%20Project/Code/Outputs/shockfm_pilot03_holdout_v1/holdout_metrics.csv), [representation comparisons](./Final%20Project/Code/Outputs/shockfm_representation_ablation_canonical01/representation_ablation_metrics.csv) and [seed checks](./Final%20Project/Code/Outputs/shockfm_seed_robustness_canonical01/seed_robustness_metrics.csv). |
| [Data](./Final%20Project/Data) | [100 CSVs of historical options data](./Final%20Project/Data/Options) and a [file-size example](./Final%20Project/Data/MBO_L2_Depth10) for a single day of order-book data. |

**Data availability.** The full licensed tick archive and proprietary trading software remain private. You can inspect the saved results directly. Rerunning the futures experiments requires the original data and directory layout.

## Homework

| Assignment | Written work | Supporting files |
| --- | --- | --- |
| [HW2](./HW2) · Geometric Brownian motion | [Problem](./HW2/GBM%20Problem.pdf) · [Written answers](./HW2/HW%202%20RESUBMIT%20-%20Nathaniel%20Coulter%20Written%20Answers.pdf) | [250-step Excel workbook](./HW2/GBM_250.xlsx) |
| [HW3](./HW3) · Monte Carlo pricing of European calls | [Submission](./HW3/HW%203%20RESUBMIT-%20Nathaniel%20Coulter.pdf) · [Benchmark analysis](./HW3/code/HW3_Benchmark_Analysis.pdf) | [Python and C++](./HW3/code) · [LaTeX](./HW3/LaTex) · [Figures](./HW3/figures) · [Prices and timings](./HW3/outputs) |
| [HW4](./HW4) · Constant elasticity of variance | [Submission](./HW4/HW%204%20RESUBMIT%20-%20Nathaniel%20Coulter.pdf) · [Simulated paths](./HW4/outputs/HW4_full_20261222_231101_071368_paths.pdf) | [Python and C++](./HW4/code) · [Convergence, prices and timings](./HW4/outputs) |

The [HW3 benchmark guide](./HW3/code/HW3_Benchmark_Readme.txt) covers 250-step simulation and direct terminal sampling. The [HW4 guide](./HW4/code/README.txt) covers the Euler, Milstein and exact simulation runs.

## Repository tree

```text
Smirnov/
├── Bloomberg Certificates/       3 completion certificates
├── Final Project/
│   ├── Code/
│   │   ├── Analysis Scripts/
│   │   ├── Outputs/
│   │   └── ShockFM Models/
│   ├── Data/
│   │   ├── MBO_L2_Depth10/
│   │   └── Options/
│   └── *.pdf                     Report, slides and paper
├── HW2/                          Problem, answers and workbook
├── HW3/                          Submission and benchmarks
│   ├── LaTex/
│   ├── code/
│   ├── figures/
│   └── outputs/
├── HW4/                          Submission and CEV study
│   ├── code/
│   └── outputs/
└── README.md
```

## Bloomberg certificates

[Finance Fundamentals](./Bloomberg%20Certificates/certificate_of_completion%20Bloomberg%20Finance%20Fundamentals.pdf) · [Market Concepts](./Bloomberg%20Certificates/certificate_of_completion%20Bloomberg%20Market%20Concepts.pdf) · [Spreadsheet Analysis](./Bloomberg%20Certificates/certificate_of_completion%20Bloomberg%20Spreadsheet%20Analysis.pdf)
