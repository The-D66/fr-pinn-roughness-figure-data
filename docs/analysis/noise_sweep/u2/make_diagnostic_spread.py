"""FR-PINN peak location, peak height and equivalent width on the Figure 6 grid."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import u2_figure_common as C
import make_fig_merged_comprehensive as benchmark


def equivalent_width(profile):
    increment = np.maximum(profile - benchmark.N_BASE, 0)
    if increment.max() <= 0:
        raise ValueError("Equivalent width requires a positive peak increment")
    return np.trapezoid(increment, benchmark.XG) / increment.max()


def case_metrics(scale, family):
    if benchmark.ARM != "si" or not benchmark.USE_GATE:
        raise ValueError("The diagnostic spread figure requires the final same-rule, gated benchmark")
    reference = benchmark.truth(scale, family)
    profiles, _ = benchmark.final_profiles(scale, family, "FR-PINN")
    rows = []
    for profile in profiles:
        metrics = C.evaluate_profile(profile, reference, benchmark.XG, benchmark.PAR[scale][0],
                                     x_c=benchmark.X_C)
        location = abs(metrics["loc_center_m"] - benchmark.X_C) if scale == "flat" else metrics["dx_c_abs_m"]
        peak = metrics["pk_win"]
        if metrics["pk_win_nopeak"]:
            peak = (metrics["peak_pred"] - benchmark.N_BASE) / (reference.max() - benchmark.N_BASE)
        rows.append((location, peak, equivalent_width(profile) / equivalent_width(reference)))
    return np.asarray(rows)


def main(results):
    C.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(C.AGU_FULL_W, 72 * C.MM))
    fig.subplots_adjust(left=.08, right=.985, bottom=.30, top=.89, wspace=.34)
    offsets = np.linspace(-.32, .32, len(benchmark.SEEDS))
    box_edge = mpl.colors.to_rgba(C.C_FR, .80)
    for panel, (ax, title, ylabel, ideal) in enumerate(zip(
            axes, ["Center location", "Peak increment", "Equivalent width"],
            ["Absolute error (m)", "Estimated / reference", "Estimated / reference"], [0, 1, 1])):
        ax.set_title(title)
        C.panel_label(ax, "abc"[panel])
        ax.set_ylabel(ylabel)
        ax.axhline(ideal, color=C.C_GUIDE, ls="--", lw=.8)
        ax.annotate(
            "Ideal = 0 m" if panel == 0 else "Ideal = 1",
            xy=(.025 if panel == 0 else .975, ideal), xycoords=ax.get_yaxis_transform(),
            xytext=(0, 2), textcoords="offset points",
            ha="left" if panel == 0 else "right", va="bottom", fontsize=7, color="#595959",
        )
        for group, family in enumerate(benchmark.TYPES):
            for i, scale in enumerate(benchmark.SCALES):
                x = 4 * group + i
                values = results[family, scale][:, panel]
                ax.boxplot(
                    [values], positions=[x], widths=.60, patch_artist=True,
                    whis=1.5, showfliers=False, manage_ticks=False, zorder=2,
                    boxprops=dict(facecolor=mpl.colors.to_rgba(C.C_FR, .22),
                                  edgecolor=box_edge, linewidth=.55),
                    whiskerprops=dict(color=box_edge, linewidth=.55),
                    capprops=dict(color=box_edge, linewidth=.55),
                    medianprops=dict(color=C.C_FR, linewidth=.9, solid_capstyle="butt"),
                )
                ax.scatter(x + offsets, values, s=5.5, facecolors=C.C_FR,
                           edgecolors="white", linewidths=.22, zorder=3)
        ax.set_xticks(range(8), ["F", "St", "Sh", "E"] * 2)
        ax.set_xlim(-.55, 7.55)
        ax.axvline(3.5, color=C.C_GUIDE, lw=.5, alpha=.65)
        for x, name in [(1.5, "Gaussian"), (5.5, "Square")]:
            ax.text(x, -.19, name, transform=ax.get_xaxis_transform(), ha="center")
    out = Path(__file__).resolve().parent / "figures_u2/fig_diagnostic_spread"
    with mpl.rc_context({"savefig.bbox": None}):
        fig.savefig(out.with_suffix(".pdf"))
        fig.savefig(out.with_name(out.name + "_preview.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    results = {(family, scale): case_metrics(scale, family)
               for family in benchmark.TYPES for scale in benchmark.SCALES}
    for key, values in results.items():
        print(*key, "mean", values.mean(0), "range", values.min(0), values.max(0))
    main(results)
