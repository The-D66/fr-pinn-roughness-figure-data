# FR-PINN for localized roughness anomalies in open channels

This repository accompanies the revised Water Resources Research manuscript *FR-PINN: A Fourier–Radial Basis Function Physics-Informed Neural Network for Diagnosing Localized Roughness Anomalies in Open Channels*. All observations are synthetic. The experiment covers a 10 km reach, 15 m wide, with 11 gauges sampled every 10 s for 7,200 s.

- [Figures 1–9 and S1–S5](figures/README.md) link each PDF and 1000 dpi PNG to its plotting code and input data.
- [Tables 1–4 and S1–S11](tables/README.md) give the values at manuscript precision. [Data notes](data/README.md) explain the underlying arrays, metrics and historical table numbers.
- [Experiments](experiments.csv), [model weights and settings](model_index.csv), [matched observations](paired_inputs.csv) and [hydraulic references](truth_index.csv) are indexed by run ID or reference file.
- [Training records](history/README.md) include all recorded loss steps, candidate scores, saved cycle checkpoints and redacted logs for the revised experiments.
- [Citation metadata](CITATION.cff) lists the authors of the software and data.

The [original figure archive](https://github.com/The-D66/fr-pinn-roughness-figure-data/tree/201b6003a075ac8b80be53ea0ec5d0239987a276) remains accessible at its original commit. Figure numbering, observation protocols and baseline comparisons changed in the revision. Use the files from one version together.

## Reproduce the figures and tables

Run these POSIX shell commands from the repository root. The saved results suffice for this workflow. Each command runs in a fresh Python process so that the solver modules remain separate. Keep Python assertions enabled.

```sh
shasum -a 256 -c SHA256SUMS
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-figures.txt
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/verify_inputs.py
python -B scripts/verify_results.py
python -B scripts/control_grid.py
python -B scripts/sensitivity.py
python -B scripts/reproduce.py reproduced
python -B scripts/verify_reproduction.py reproduced
```

On Linux, the equivalent checksum command is `sha256sum -c SHA256SUMS`. Use a new output directory for each run. To reproduce a subset, supply the same selection to both commands.

```sh
python -B scripts/reproduce.py scratch/plots --figures 3 6 7 S4
python -B scripts/verify_reproduction.py scratch/plots --figures 3 6 7 S4
```

Every run exports 12 numerical tables as CSV and three definition or settings tables as LaTeX. The comparison checks their text and renders the requested PDFs at 144 dpi for an exact RGB comparison with the manuscript figures. PDF metadata can differ. Fonts and rendering libraries can change pixels across platforms. The numerical checks run independently of the image comparison.

## Load models and run simulations

The full environment includes the plotting dependencies, PyTorch, pymoo and Clawpack. The pins describe the tested macOS environment. Choose a PyTorch build compatible with the target device. Building Clawpack may require C and Fortran compilers.

```sh
python -m pip install -r requirements.txt
python -B scripts/reload_model.py all
python -B scripts/run_case.py fr_g_standard_s42
```

The last command previews the job. [Instructions for running experiments](#recompute-selected-experiments) cover the hydraulic reference, training, assimilation, NSGA-II and postprocessing. The full 16,000-cell reference fields can be regenerated. The archive contains the gauge series, sampled fields, neural networks, estimates and [training records](history/README.md). Run `python -B scripts/verify_history.py --models` to check the recorded losses, checkpoint selection, network snapshots and experiment logs.

| Task | Entry point | Implementation |
| --- | --- | --- |
| Generate hydraulic reference fields | [generate_truth.py](scripts/generate_truth.py) | [PyClaw solver](src/pyclaw_solver.py), [channel parameters](src/config.py) |
| Load neural networks | [reload_model.py](scripts/reload_model.py) | [InversePINN, Fourier features and multiscale RBF](src/models.py) |
| Train inverse and prescribed-roughness networks | [run_case.py](scripts/run_case.py) | [Job definitions](docs/analysis/wrr_rerun/workflow.py), [training setup](src/run_noise_sweep.py), [alternating updates](src/train_curriculum.py), [sensitivity kernel](src/kernel_term.py) |
| Construct paired inputs | [verify_inputs.py](scripts/verify_inputs.py) | [Measurements](src/dataset.py), [station noise](src/obs_noise.py), [inflow estimate](src/q_estimator.py) |
| Replay the Gauss–Newton correction and terminal fit | [postprocess.py](scripts/postprocess.py) | [Correction and fit](src/wrr_gn.py), [profile metrics](src/noise_metrics.py) |
| Run 4D-Var or ES-MDA | [run_case.py](scripts/run_case.py) | [Assimilation methods](docs/analysis/noise_sweep/u2/si/patch/experiments.py), [shared-input solver](docs/analysis/noise_sweep/u2/si/patch/pyclaw_solver.py) |
| Run or replay NSGA-II | [run_case.py](scripts/run_case.py), [replay_nsga.py](scripts/replay_nsga.py) | [Paired searches](nsga/nsga_paired.py), [separate sensitivity experiment](scripts/sensitivity.py) |
| Regenerate plots and numerical tables | [reproduce.py](scripts/reproduce.py) | [Figure index](figures/README.md), [table calculations](docs/analysis/wrr_rerun/paper_tables.py), [smoothing and noise tests](docs/analysis/wrr_rerun/supplement_checks.py) |

## Computing environments

| Platform | Python | NumPy | SciPy | PyTorch | Clawpack | pymoo |
| --- | --- | --- | --- | --- | --- | --- |
| Linux, CUDA | 3.10.12 | 1.26.4 | 1.15.3 | 2.14.1+cu130 | 5.14.0 | 0.6.2 |
| macOS, Apple silicon | 3.11.13 | 2.4.4 | 1.17.1 | 2.11.0 | 5.14.0 | 0.6.2 |

See `model_index.csv` for the device used for each neural network. The 40 paired NSGA-II searches used CPUs on both platforms. Each corresponding file in `settings/` lists the Python, NumPy, SciPy and pymoo versions used for that search. Matplotlib 3.10.9 generated the figures. The initial collocation count in the settings is 20,000. Adaptive refinement retains at most 22,000 points. Recorded inverse training steps exclude the two 50-update warm-ups in cycles 2 and 3.

## Inputs and estimates

- `experiments.csv` lists 446 jobs in total, including 334 simulation, training and assimilation jobs, 34 postprocessing branches, 40 matched NSGA-II searches, five benchmark uniform-roughness controls and 33 higher-noise runs. Some ES-MDA jobs also evaluate prior settings, giving 16 additional results. The four extra device-specific runs used for the Gaussian matrix are labeled `mps_s9_` in `model_index.csv`.
- `paired_inputs.csv` maps each of eight benchmark cases and five seeds (42, 43, 44, 48, 49) to one record shared by four methods. The original archive hash identifies the run input before path metadata were removed. The distributed hash identifies the portable file in this release. Model and observation IDs can differ when multiple runs share the same file.
- `reference_gauges.npz` is keyed by reference SHA-256 from `truth_index.csv` plus `_x`, `_t`, `_h` or `_u`. The 38 reference simulations include uniform roughness. The extracted series contain nine interior records and two endpoint records. The complete 16,000-cell fields can be regenerated individually.
- Each station-v2 file in `observations/` contains interior measurements (`obs_h`, `obs_u`, 9 × 721), boundary records (`bc_h`, `bc_u`, 721 × 2) and the estimated initial state (`ic_x`, `ic_h`, `ic_u`, `ic_hu`, 2,000 cells). Each seed defines 22 independent error streams. Standard deviations are 0.003 m and 0.010 m/s in the benchmark. IDs starting with `high_`, `n20_` and `n50_` use depth and velocity standard deviations of (10 mm, 0.030 m/s), (20 mm, 0.040 m/s) and (50 mm, 0.050 m/s) at all eleven gauges, including the inlet and outlet. The same realization is intentionally shared across competing methods.
- Coordinates are in metres, time in seconds, depth in metres, velocity in m/s, discharge in m³/s, and Manning roughness in s m⁻¹ᐟ³. The initial condition uses a background simulation corrected by gauge residuals. The true full field is used in constructing synthetic observations and in evaluation.
- `model_index.csv` lists 174 inverse networks, 30 prescribed-roughness state networks, four Gaussian matrix runs, five uniform controls and 33 additional networks for the noise tests. `models/` stores array-only tensors and a JSON constructor description. Use `scripts/reload_model.py` for an example. `settings/`, `profiles/`, `anchors/` and `postprocessing/` retain the numerical settings, selected profiles and correction stages. Network inputs are x/10,000 and t/7,200.
- `data/profiles.npz` uses a 500-point grid including both endpoints. The prefixes `fr`, `var`, `es` and `nsga` identify methods. Assimilation profiles used in the benchmark have the `_smoothed` suffix. For the Gaussian matrix use the `_gn` profiles, with `s10_` for the four repeated seed-44 benchmarks. For the four repeated matrix controls, rerun the corresponding unprefixed ID on MPS in a separate output directory. All 16 matrix combinations use CUDA for seeds 42 and 43 and MPS for seed 44. The five-seed FR-PINN benchmark uses CUDA throughout.
- The NSGA-II archive retains final fronts and the selected solution and objective history across 100 generations. Figure S3 uses a separate fixed realization with the earlier spin-up and estimated inflow. The six default points share one run. The 12 one-at-a-time changes and the default are independent of the four-method comparison.

## Conditional smoothing and noise sensitivity

The four-method comparison covers 160 paired inversions. To reproduce Table S10, the script uses the profiles before smoothing (after any GN update in FR-PINN) and applies the same conditional filter once to each method. Only the benchmark column includes the final FR-PINN amplitude fit. The NSGA-II benchmark remains the original knee. Smoothed NSGA-II profiles are derived estimates without new Pareto objective evaluations.

Figure 8 and Table S11 use the same three seeds (42, 43 and 44) in all four noise conditions. These give 36 profiles, including 12 uniform-roughness controls. The five-seed check for 3 and 10 mm also includes seeds 48 and 49. Its summaries and individual values are in `data/noise_five_seed.csv` and `data/noise_five_seed_runs.csv`. The two analyses share 18 profiles. In `data/supplement_s11_runs.csv`, `pre_gn_increment`, `post_gn_increment`, `before_fit_increment` and `max_increment` give the reach-wide maximum above the background before GN, after GN, after conditional smoothing and after amplitude fitting. The peak error in panel (b) uses the evaluation rule in Section 3.2.2 of the paper. An alarm requires both the height criterion in panel (c) and the prominence and width in Section S4.2.

For each unprefixed benchmark ID, the IDs prefixed by `high_`, `n20_` and `n50_` keep the hydraulic reference and seed. All four levels use the same independent streams across stations and variables, scaled to their respective measurement precisions. The inflow and initial state are recalculated for each noise level. The solver, seed, alarm rule and training schedule are fixed. The noise scales used for the station loss and terminal fit follow the measurement precision. The sensitivity kernel uses its original fixed scales. Use the command below to export both tables from saved profiles without training.

```sh
python -B docs/analysis/wrr_rerun/supplement_checks.py --out runs/supplement
```

## Recompute selected experiments

Run the hydraulic reference first when a full field is needed. A single field takes about 176 MiB. The generator compares every extracted gauge series with its archived counterpart and records the file digest and numerical differences. Use only trusted, locally generated full fields. These local solver files are NumPy dictionaries. The distributed numerical arrays load without pickle.

```sh
python -B scripts/generate_truth.py fr_g_standard_s42 --out truth
python -B scripts/grid_check.py --truth truth --out runs/grid
python -B scripts/run_case.py fr_g_standard_s42
python -B scripts/run_case.py fr_g_standard_s42 --run --truth truth --out runs/training
python -B scripts/run_case.py es_g_standard_s42 --run --truth truth --out runs/assimilation
python -B scripts/run_case.py var_g_standard_s42 --run --truth truth --out runs/assimilation
python -B scripts/run_case.py nsga_gaussian_standard_s42 --workers 4 --run --out runs/nsga
```

Without `--run`, the launcher reports the input and run order. Assimilation reads the archived paired observations. NSGA-II uses the included observations directly. One full search requires 10,000 hydraulic evaluations. The separate Figure S3 workflow can check one chosen solution using `python -B scripts/sensitivity.py pm50 --truth truth` or repeat that search by adding `--run runs/sensitivity --workers 4`. Its reference check requires the original field encoding.

To check the NSGA-II solutions without repeating the optimization, run `python -B scripts/replay_nsga.py all` in an environment with Clawpack. This runs one unsteady forward simulation for each of the 40 selected roughness profiles, checks the 721 samples at all 11 gauges for both variables and recomputes both objectives. Replace `all` with one search ID to check a single case.

For Table S11 use a higher-noise ID from `experiments.csv`, such as `high_fr_g_standard_s42`, `n20_fr_g_extreme_s42` or `n50_null_s42`. All levels share the same hydraulic reference for each case. Generate that reference only once. Use a new output folder for a fresh training.

```sh
python -B scripts/run_case.py high_fr_g_standard_s42 --run --truth truth --out runs/high --workers 4
python -B scripts/postprocess.py high_fr_g_standard_s42 --out runs/replay
```

For a uniform control use `null_s42` in both the generator and launcher. The benchmark uniform-control launcher requires CUDA. For a regenerated field whose file hash differs across platforms, inspect the JSON output from the generator first. The launcher accepts `--allow-regenerated` only after its numerical reference check. Hardware and library versions can affect new optimizations. Use the archived results to check manuscript values and recorded times.

The 40 matched FR-PINN profiles include 20 cases where GN was triggered. To compare an active correction with the same saved profile and zero GN step factor, run the following commands. Both retain the downstream fit. Use `data/paired_nse.csv` to compare the immediate GN change before downstream operations.

```sh
python -B scripts/postprocess.py fr_g_extreme_s42 --out runs/with-step
python -B scripts/postprocess.py fr_g_extreme_s42 --out runs/zero-step --skip-gn
```

The outputs retain each correction stage and the final estimate. The final profile includes any smoothing and amplitude fitting. Three matched controls at each of the four noise levels describe the simulated background test only. They cannot establish a field false-alarm probability.

## AI assistance statement

This repository was organized and documented with AI assistance. All numerical
data and figures were produced by the authors' own simulations and experiments.
AI tools were used to match each figure with its supporting data files and
arrange them into the corresponding directories, and to write the git helper
scripts that publish only the intended file types.
