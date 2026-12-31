# Revised figure and table data

For Figure 3, forward_reference.npz supplies the FVM cross sections with
and without an anomaly at 0.5, 1 and 1.5 hours, as well as the gauge locations.
Use Q = 15 h u to convert depth and velocity to discharge in cubic metres per second.

Figure 7 and Section S4.3 use the 18 five-run means in position_means.csv.
position_spearman.csv reports two-sided Spearman tests with average ranks for
ties. The last four entries concern the distinct upstream-gauge analysis.

Each of eight benchmarks has five matched observation sets for four methods.
Use figure6_s5_by_seed.csv for Figure 6, Figure S5 and Table S8. The corresponding
profile keys in profiles.npz use fr, var, es and nsga prefixes and suffixes s42,
s43, s44, s48 and s49. Use the _smoothed entries for the two assimilation methods.
The x_m array gives the 500-point plotting grid in metres. File names retain the
original table numbers. table_s9.csv is now Table S8 and table_s10.csv is Table S9.
The latter is the separate three-seed amplitude and width experiment.

paired_nsga.csv records the input hashes and selected solutions. For Figure S4,
nsga_history.npz supplies each retained front (front_X, front_F), zero-based
knee_idx and 100 generations of selected profiles (knee_n) and scaled depth and
velocity RMSE (knee_f). Each generation represents 100 new evaluations.
nsga_sensitivity.csv is the earlier separate one-seed parameter sweep for Figure S3.
It is excluded from the four-method performance scores.

controls.csv pairs the constant-background control with the Standard Gaussian.
Use controls.npz for the negative profiles (null_s{seed}_final) and profiles.npz
for the positives (fr_g_standard_s{seed}). An alarm requires a local peak above
background with height at least 0.025, prominence at least 0.005 and width at
half prominence at least 1.5 grid intervals. in_window tests proximity to 4.2 km
within 1 km and applies to localization of the positive control only.

Tables S10 and S11
-------------------
Use supplement_s10.csv and supplement_s11.csv for the new tables. Each has
a matching _runs.csv for the individual profiles. Earlier filenames beginning
with s10 or table_s10 refer to the Gaussian matrix now printed in Table S9.
For S11 the peak error is 100 times the absolute relative error in increment.
A blank score indicates an undefined quantity under uniform roughness.

The [figure index](../figures/README.md) lists direct plotting inputs.
The [numbered tables](../tables/README.md) use the revised numbering.
The `outputs` column in [experiments.csv](../experiments.csv) identifies
the results that use each job. A job can contribute to several analyses.

- Figure 3 uses `fwd_depth4_ffe_s42`. All 30 forward runs enter Figure 9.
- Figure 4 uses one loss history and 32 distinct timing runs.
- Figure 6 covers 160 inversions. Figure S5 uses the 40 FR-PINN runs.
- For Figure S2, [s2_points.csv](s2_points.csv) lists the input IDs behind each
  plotted value. Multiple IDs are separated by a vertical bar. The 16
  [ES-MDA variants](es_screen_s42.csv) are generated within the two
  corresponding `_s42_c2` jobs.
- Table S9 uses 44 jobs in the experiment index plus four independent
  `mps_s9_` models in [model_index.csv](../model_index.csv).
- Figure S3 uses a [separate series of searches](../nsga_sensitivity/).
  Figures 2 and 5 use analytical definitions. The mesh study for Table 1
  uses [grid_check.py](../scripts/grid_check.py).
