# Figures and source data

Open a figure in either format below. The PDFs reproduce the revised manuscript figures. Figure 1 and its vector template omit the embedded editing metadata and the old thumbnail. The PNGs are 1000 dpi rasterizations of those PDFs. The raster resolution describes the export, including any embedded artwork.

To redraw an individual figure from the repository root, run `python -B scripts/reproduce.py scratch/example --figures 8` with the desired number in place of `8`. Use a fresh directory. [The driver](../scripts/reproduce.py) resolves paths and runs the plotting modules with the archived inputs. Some modules also contain older standalone entry points for the original research workspace.

## Main article

| Figure | Topic | Plotting code | Principal inputs |
| --- | --- | --- | --- |
| 1 · [PDF](pdf/Figure1.pdf) · [PNG](png_1000dpi/Figure1.png) | Inversion workflow | [Workflow](../docs/analysis/noise_sweep/u2/make_workflow_diagnosis.py) | [Vector drawing](../docs/WRR-FR-PINN/M_algorithm_flowchart_latest.pdf), [profiles](../data/profiles.npz) and [scores](../data/figure6_s5_by_seed.csv) for the Standard Gaussian example, seed 42 |
| 2 · [PDF](pdf/Figure2.pdf) · [PNG](png_1000dpi/Figure2.png) | Channel and inflow | [Setup](../docs/analysis/wrr_figs/make_fig_wrr02_setup.py) | [Channel parameters](../src/config.py) and the analytical hydrograph in the plot script |
| 3 · [PDF](pdf/Figure3.pdf) · [PNG](png_1000dpi/Figure3.png) | Hydraulic verification | [State fields](../docs/analysis/wrr_figs/make_fig_wrr03_heatmap_u2.py) | [Sampled fields](../data/fwd_dense_sub.npz), [reference sections](../data/forward_reference.npz), [metrics](../data/fwd_metrics.json), [state network](../models/fwd_depth4_ffe_s42.npz) |
| 4 · [PDF](pdf/Figure4.pdf) · [PNG](png_1000dpi/Figure4.png) | Training convergence | [Convergence](../docs/analysis/wrr_figs/make_fig_wrr04_convergence_u2.py) | [Loss history](../data/inverse_loss_history.csv), [32 timing runs](../data/u2d_cycle_times.tsv) and estimates at steps [8,000](../data/n_pred_epoch_8000.npy), [16,000](../data/n_pred_epoch_16000.npy) and [24,000](../data/n_pred_epoch_24000.npy) |
| 5 · [PDF](pdf/Figure5.pdf) · [PNG](png_1000dpi/Figure5.png) | Prescribed roughness anomalies | [Profiles](../docs/analysis/wrr_figs/make_fig_wrr05_anomalies.py), [truth check](../scripts/plot_setup.py) | [Table 4](../tables/Table4.csv) gives the parameters. The script checks all eight curves against the [archived reference columns](../profiles/). |
| 6 · [PDF](pdf/Figure6.pdf) · [PNG](png_1000dpi/Figure6.png) | Four-method benchmark | [Comparison](../plot/make_fig_merged_comprehensive.py), [paired input reader](../docs/analysis/wrr_rerun/paper_figures.py) | [Profiles](../data/profiles.npz), [160 sets of scores](../data/figure6_s5_by_seed.csv) and [40 matched inputs](../paired_inputs.csv) |
| 7 · [PDF](pdf/Figure7.pdf) · [PNG](png_1000dpi/Figure7.png) | Anomaly position and gauge spacing | [Geometry](../docs/analysis/noise_sweep/u2/make_position_geometry.py) | [Run metrics](../data/profile_metrics.csv) at 18 positions and five seeds, [position means](../data/position_means.csv), [rank tests](../data/position_spearman.csv) |
| 8 · [PDF](pdf/Figure8.pdf) · [PNG](png_1000dpi/Figure8.png) | Measurement noise | [Noise panels](../docs/analysis/wrr_rerun/measurement_noise.py) | [36 estimates](../data/supplement_s11_runs.csv) from three cases, four noise levels and three common seeds. [Table S11](../tables/TableS11.csv) reports the averages. |
| 9 · [PDF](pdf/Figure9.pdf) · [PNG](png_1000dpi/Figure9.png) | Network ablation and localization | [Ablation](../docs/analysis/wrr_rerun/ablation.py), [unit removal](../docs/analysis/noise_sweep/u2/analysis/make_fig7_b_unit_removal.py) | [Profiles](../data/profiles.npz), [RBF](../data/fr_g_standard_s42_weights.npz) and [MLP](../data/fr_u2b_b_a010_g_std_s42_weights.npz) weights, [Fourier features](../data/ffe_all.jsonl), [paired forward runs](../data/per_seed.csv) |

The square plateau extends from the center minus twice the Gaussian scale to the center plus twice that scale. Its width is four times the scale. The Extreme pair uses a peak increment of 0.12 and a scale of 20 m. Figure 6 displays the mean of the five estimated profiles for each method and case. The archived arrays retain the individual estimates and unrounded scores.

## Supporting information

| Figure | Topic | Plotting code | Principal inputs |
| --- | --- | --- | --- |
| S1 · [PDF](pdf/FigureS1.pdf) · [PNG](png_1000dpi/FigureS1.png) | FR-PINN settings | [FR-PINN sensitivity](../docs/analysis/noise_sweep/u2/make_si_sensitivity.py) | [Seed 42 fits](../data/fr_sensitivity_s42.csv) |
| S2 · [PDF](pdf/FigureS2.pdf) · [PNG](png_1000dpi/FigureS2.png) | 4D-Var and ES-MDA settings | [Baseline sweeps](../docs/analysis/wrr_rerun/paper_figures.py) | [Plotted values and contributing runs](../data/s2_points.csv), [profile metrics](../data/profile_metrics.csv) and [ES-MDA prior settings](../data/es_screen_s42.csv) |
| S3 · [PDF](pdf/FigureS3.pdf) · [PNG](png_1000dpi/FigureS3.png) | NSGA-II settings | [Sensitivity](../docs/analysis/noise_sweep/u2/make_si_sensitivity.py) | [Single-seed sweep](../data/nsga_sensitivity.csv) and [13 distinct solutions](../nsga_sensitivity/solutions.npz) |
| S4 · [PDF](pdf/FigureS4.pdf) · [PNG](png_1000dpi/FigureS4.png) | NSGA-II search histories and fronts | [Paired searches](../docs/analysis/wrr_rerun/paper_figures.py) | [Search history](../data/nsga_history.npz), [selected solutions](../data/paired_nsga.csv), [gauge responses](../data/nsga_hydraulics/) |
| S5 · [PDF](pdf/FigureS5.pdf) · [PNG](png_1000dpi/FigureS5.png) | Variation across seeds | [Diagnostic spread](../docs/analysis/noise_sweep/u2/make_diagnostic_spread.py) | The 40 FR-PINN [profiles](../data/profiles.npz) from the [paired benchmark](../data/figure6_s5_by_seed.csv) |

## Regenerate PNGs

Figure 9 uses PyMuPDF. The other PNGs use Poppler's `pdftocairo`. Run the following from the repository root to export copies into a separate directory. Different renderers can produce different pixels from the same PDF.

```sh
mkdir -p scratch/png_1000dpi
for pdf in figures/pdf/Figure*.pdf; do
    name=$(basename "$pdf" .pdf)
    if [ "$name" = Figure9 ]; then
        continue
    fi
    pdftocairo -singlefile -png -r 1000 "$pdf" "scratch/png_1000dpi/$name"
done
python -B - <<'PYTHON'
import fitz

with fitz.open("figures/pdf/Figure9.pdf") as doc:
    image = doc[0].get_pixmap(dpi=1000, alpha=False)
    image.save("scratch/png_1000dpi/Figure9.png")
PYTHON
```
