# FR-PINN roughness figure data

This repository contains the data package and 1000 dpi PNG images supporting
Figures 2–9 of the manuscript *FR-PINN: A Fourier--RBF Physics-Informed Neural
Network for Diagnosing Localized Roughness Anomalies in Open Channels*.

Only PNG images are provided. PDF figure files, plotting scripts, training
drivers, and unrelated historical outputs are intentionally excluded.

## Image files

The final images are in `figures/png_1000dpi/`. Figure 2 and Figure 5 are
composite manuscript figures; their subpanels have been combined into one PNG
per numbered figure. The directory therefore contains exactly eight PNG files.

## Figure 2 — Numerical setup

`figures/png_1000dpi/figure_02_numerical_setup.png` contains the two setup
subpanels drawn directly from the analytical parameters in
`data/figure_02_setup/setup_parameters.json`.

The first image uses the 10 km channel domain, the constant background
Manning coefficient `0.03`, and a Gaussian anomaly with amplitude `0.05`,
center `4200 m`, and width `300 m`. The second image uses the inflow
hydrograph parameters in the same JSON file, including the 3-hour simulation
duration and the 1–3 hour training window. No trained model or observation
file is required for this figure.

## Figure 3 — Space–time forward verification

`figures/png_1000dpi/figure_03_forward_verification.png` compares the dense
PyClaw finite-volume truth with the FR-PINN state prediction for the Gaussian
standard case.

The compact prediction artifacts are in
`data/figure_03_forward_verification/`. The CSV and NumPy state-comparison
files contain the forward-verification state data, and `model_final.pth` is
the checkpoint used for the FR-PINN prediction. The dense PyClaw truth is not
stored as a binary file because it is large and is reproducible from
`reproduce/pyclaw_truth/generate_heatmap_truth.py` using the fixed case
parameters documented there.

## Figure 4 — Training and inversion convergence

`figures/png_1000dpi/figure_04_convergence.png` uses the eight FR-PINN
Gaussian/Square cases in `data/figure_04_convergence/`.

Each case directory contains the inverse-loss history CSV, the annotated
inverse-result CSV and NumPy array, and the saved epoch prediction arrays used
for the convergence and intermediate-profile diagnostics. Directory names
encode the anomaly shape and scale: `flat`, `standard`, `sharp`, and
`extreme`.

## Figure 5 — Anomaly profiles

`figures/png_1000dpi/figure_05_anomaly_profiles.png` contains the two anomaly
profile subpanels generated directly from the complete Gaussian and square
parameter sets in
`data/figure_05_anomaly_profiles/anomaly_parameters.json`.

The shared background coefficient is `0.03` and the anomaly center is
`4200 m`. The four amplitude/width combinations are flat `(0.02, 1000 m)`,
standard `(0.05, 300 m)`, sharp `(0.08, 100 m)`, and extreme `(0.12, 20 m)`.
No training result is needed for this figure.

## Figure 6 — Comprehensive method comparison

`figures/png_1000dpi/figure_06_comprehensive_comparison.png` combines four
methods across the eight Gaussian/Square cases.

The FR-PINN and Pure-PINN result arrays are in
`data/figure_06_comprehensive_comparison/` with filenames identifying the
method, shape, and scale. The 4D-Var and ES-MDA prediction arrays use the
corresponding case names and method suffixes. `metrics.csv` contains the
formal data-assimilation metrics, while `da_comprehensive_v4.pkl` is the
cached comparison summary used by the manuscript figure.

## Figure 7 — Fourier-feature state ablation

`figures/png_1000dpi/figure_07_ffe_state_ablation.png` uses eight mechanism
checkpoints: Fourier and raw-coordinate state inputs for Gaussian standard,
Gaussian extreme, Square standard, and Square extreme cases.

The corresponding checkpoint folders, configuration JSON files, Fourier
matrices, and compact state profiles are in
`data/figure_07_ffe_ablation/`. The files named `state_truth.npz` contain the
case-specific hydraulic truth, and `normal_state_truth.npz` contains the
normal reference state used to identify the affected region.

## Figure 8 — Fourier peak-distance attribution

`figures/png_1000dpi/figure_08_ffe_peak_distance.png` is based on the 21-seed
summary file `data/figure_08_ffe_peak_distance/ffe_peak_distance_21seeds.csv`.
The plotted quantities are the nearest periodic Fourier-feature peak distance
from the anomaly center and the normalized first-layer connection weight,
including the median and interquartile summaries used in the final figure.

## Figure 9 — RBF localization

`figures/png_1000dpi/figure_09_rbf_localization.png` uses the sixteen Gaussian
amplitude–width experiments in `data/figure_09_rbf_localization/`.

Each case folder contains the final FR-PINN checkpoint and its annotated
inverse-result array. Folder names encode the amplitude and width, covering
amplitudes `0.02`, `0.05`, `0.08`, and `0.12` and widths `20`, `100`, `300`,
and `1000 m`. The raw RBF weights are read from the checkpoint; the annotated
arrays provide the associated spatial prediction data.

## Reproduction boundary

This is a figure/data archive. It contains the manuscript figure PNGs, the
supporting data files used by each figure, and the small PyClaw truth wrapper
in `reproduce/pyclaw_truth/`, which regenerates the dense solver truth for
Figure 3 by delegating to the original source repository.

All paths and filenames in this README are relative to the repository root.

## AI assistance statement

This repository was organized and documented with AI assistance. All numerical
data and figures were produced by the authors' own simulations and experiments.
AI tools were used to match each figure with its supporting data files and
arrange them into the corresponding directories, and to write the git helper
scripts that publish only the intended file types.
