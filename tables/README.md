# Tables in manuscript order

[Reproduce the tables](../README.md#reproduce-the-figures-and-tables) with the same command as the figures. The CSV files contain numerical values rounded as in the manuscript. Read the source data for calculations that require full precision. Tables S1, S3 and S4 preserve the original LaTeX formatting.

| Table | Contents | Source or calculation |
| --- | --- | --- |
| [1](Table1.csv) | Hydraulic mesh convergence | [Errors at five grid sizes](../data/grid_convergence.csv), [recalculation](../scripts/grid_check.py) |
| [2](Table2.csv) | Depth and discharge verification | [Full-grid window metrics](../data/forward_windows.json) |
| [3](Table3.csv) | Standard Gaussian inversion, seed 42 | [Scores](../data/table3_standard_gaussian.csv), [profile and processing stages](../profiles/fr_g_standard_s42.csv) |
| [4](Table4.csv) | Gaussian and square anomaly parameters | [Case definitions](../docs/analysis/metrics/recheck.py), [profile check](../scripts/plot_setup.py) |
| [S1](TableS1.tex) | Symbols and definitions | [LaTeX source](../data/TableS1.tex) |
| [S2](TableS2.csv) | Hydraulic verification windows | [Window metrics](../data/forward_windows.json) |
| [S3](TableS3.tex) | Four-method comparison settings | [LaTeX source](../data/TableS3.tex) |
| [S4](TableS4.tex) | Neural network and training settings | [LaTeX source](../data/TableS4.tex), [run settings](../settings/) |
| [S5](TableS5.csv) | Kernel, Gauss–Newton, smoothing and TV sensitivity | [Seed 42 fits](../data/fr_sensitivity_s42.csv) |
| [S6](TableS6.csv) | Terminal cost tolerance | [Seed 42 fits](../data/fr_sensitivity_s42.csv) |
| [S7](TableS7.csv) | 4D-Var regularization | [Profile metrics](../data/profile_metrics.csv) |
| [S8](TableS8.csv) | Eight cases and four methods | [Per-seed scores](../data/figure6_s5_by_seed.csv), [means](../data/table_s9.csv) |
| [S9](TableS9.csv) | Gaussian amplitude and width matrix | [48 runs](../data/s10_by_seed.csv), [means](../data/table_s10.csv) |
| [S10](TableS10.csv) | Conditional smoothing | [Per-profile scores](../data/supplement_s10_runs.csv), [means](../data/supplement_s10.csv) |
| [S11](TableS11.csv) | Measurement noise and alarms | [Individual runs](../data/supplement_s11_runs.csv), [means](../data/supplement_s11.csv) |

The source filenames for S8 and S9 retain their earlier numbering. The numbered exports above follow the revised supporting information. A blank score in S11 is undefined for a uniform reference profile.
