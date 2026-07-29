# PyClaw truth replacement

The dense PyClaw file used by Figure 3 is intentionally not included in this
repository. Run the generator from an environment containing the original
FR-PINN source repository and its PyClaw dependencies:

```bash
python generate_heatmap_truth.py \
  --source-repo /path/to/roughness_pinn_inv \
  --output pyclaw_solution_heatmap_gaussian_standard.npy
```

The generated file is a NumPy object dictionary with the original `x`, `t`,
`h`, and `u` arrays. The fixed case is a Gaussian anomaly with amplitude
`0.05`, center `4200 m`, and width `300 m` on a background Manning coefficient
of `0.03`.
