"""Helpers for Figures S1–S4. Run scripts/reproduce.py from the repository root."""
import csv
import string

import numpy as np
from matplotlib.lines import Line2D

from u2_figure_common import (AGU_FULL_W, C_DA, C_ES, COLORS,
                              panel_label, use_style)
import matplotlib.pyplot as plt

PAPER = None  # Set by paper_figures.render for each output directory.
LEVELS = ("Flat", "Standard", "Sharp", "Extreme")
SEED_COLORS = [COLORS[k] for k in ("blue", "orange", "purple")]
use_style()


def save(fig, stem):
    (PAPER / "out").mkdir(exist_ok=True)
    fig.savefig(PAPER / (stem + ".pdf"), bbox_inches=fig.bbox_inches)
    fig.savefig(PAPER / "out" / (stem + ".png"), dpi=360, bbox_inches=fig.bbox_inches)
    plt.close(fig)


def title(ax, index, name):
    panel_label(ax, string.ascii_lowercase[index])
    ax.set_title(name, pad=4, x=.55)


def sweep(ax, values, scores, selected, color, marker="o", ls="-"):
    """Equally spaced discrete candidates, with the benchmark setting filled."""
    x = np.arange(len(values))
    ax.plot(x, scores, color=color, lw=1, ls=ls, marker=marker, markersize=4,
            markerfacecolor="white", markeredgewidth=.8)
    ax.plot(selected, scores[selected], color=color, marker=marker, markersize=4)
    ax.set_xticks(x, [f"{v:g}" for v in values])
    ax.margins(x=.12, y=.22)


def fr_figure(source):
    with source.open() as stream:
        fits = {(r["parameter"], r["case"], float(r["value"])):
                (float(r["nse"]), float(r["peak_error"])) for r in csv.DictReader(stream)}
    specs = [
        ("kernel", "Kernel weight", [1, 5, 10, 20], 1, ["Standard"]),
        ("alpha", "Gauss–Newton step", [0, .15, .25, .35], 2, ["Sharp"]),
        ("smoothing", "Smoothing scale (m)", [200, 300, 400], 1, ["Flat"]),
        ("tv", "TV weight", [0, .005, .05], 1, ["Flat", "Standard"]),
        ("delta_pct", "Cost tolerance (%)", [0, 5, 10, 20], 2, LEVELS),
    ]
    fig = plt.figure(figsize=(AGU_FULL_W, 5.25), layout="constrained")
    grid = fig.add_gridspec(5, 3, width_ratios=[1.08, 2, 2])
    markers = ("o", "s", "^", "D")
    colors = ("#606060", C_ES, "#272727", "#777777")
    styles = ("--", "-", "-.", ":")
    for i, (parameter, setting, values, baseline, cases) in enumerate(specs):
        label = fig.add_subplot(grid[i, 0])
        label.set_axis_off()
        label.text(0, .5, setting, va="center", fontsize=8)
        axes = [fig.add_subplot(grid[i, j]) for j in (1, 2)]
        if i == 0:
            for ax, heading in zip(axes, ("NSE", "Peak-amplitude error")):
                ax.set_title(heading, fontweight="bold")
        for case in cases:
            key = "g_" + case.lower()
            scores = np.array([fits[parameter, key, v] for v in values])
            assert scores.shape == (len(values), 2)
            k = LEVELS.index(case)
            for ax, column in zip(axes, scores.T):
                ax.plot(values, column, marker=markers[k], linestyle=styles[k], color=colors[k],
                        lw=1, ms=4, markerfacecolor="white", markeredgewidth=.85)
                ax.plot(values[baseline], column[baseline], marker=markers[k], color=colors[k], ms=4)
                ax.set_xticks(values, [f"{v:g}" for v in values])
                ax.margins(x=.08, y=.18)
    handles = [Line2D([], [], marker=m, color=c, linestyle=ls, mfc="white", ms=4,
                      label=name) for name, m, c, ls in zip(LEVELS, markers, colors, styles)]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    save(fig, "fig_si_fr_settings")


def nsga_settings(source):
    fig, grid = plt.subplots(2, 3, figsize=(AGU_FULL_W, 3.2), layout="constrained")
    axes = grid.ravel()
    with source.open() as f:
        nsga = list(csv.DictReader(f))
    for ax, key in zip(axes, ("pop","sbx_eta","pm_eta","prob_var_k","prior_std","prior_sigma_m")):
        rows = sorted((r for r in nsga if r["param"]==key), key=lambda r:float(r["value"]))
        assert len(rows)==3 and all(r["status"]=="ok" and int(r["n_fwd"])==10000 for r in rows)
        sweep(ax,[float(r["value"]) for r in rows],[float(r["nse"]) for r in rows],
              next(i for i,r in enumerate(rows) if r["arm"]=="frozen"),COLORS["purple"])
        ax.set_ylim(0,1)
    names = ["Population", "Crossover index", "Mutation index",
             "Mutation factor", "Prior s.d.", "Filter width (m)"]
    for i, (ax, name) in enumerate(zip(axes, names)):
        title(ax, i, name)
    for ax in grid[:, 0]:
        ax.set_ylabel("NSE")
    save(fig, "fig_si_nsga_settings")
