"""Plot paired selected and GN-corrected estimates without terminal smoothing or scaling."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from workflow import plan
from wrr_gn import concentration


SEEDS = (42, 43, 44, 48, 49)
CASES = ("g_sharp", "s_sharp", "g_extreme", "s_extreme")


def paired(profiles, audit):
    tasks, _ = plan()
    expected = {k for k, t in tasks.items() if t["paper"] == "Fig6_S9" and t["method"] == "FR-PINN"}
    with audit.open() as f:
        evidence = [row for row in csv.DictReader(f) if row["id"] in expected]
    rows = {r["id"]: r for r in evidence}
    if len(evidence) != 40 or rows.keys() != expected:
        raise ValueError("Expected the 40 unique main runs")
    with np.load(profiles) as data:
        x = data["x_m"]
        np.testing.assert_allclose(x, np.linspace(0, 10000, 500))
        curves = {"x_m": x}
        pairs = []
        for key in sorted(expected):
            _, fam, case, seed = key.split("_")
            truth, pre, post = (data[key + s].astype(float) for s in ("_reference", "_pre_gn", "_gn"))
            active = rows[key]["gn"] == "True"
            if active != (concentration(pre) >= 0.775):
                raise ValueError("Unexpected GN routing for " + key)
            if not active:
                np.testing.assert_array_equal(pre, post)
            for name, y in (("pre_gn", pre), ("gn", post)):
                score = 1 - np.sum((y - truth)**2) / np.sum((truth - truth.mean())**2)
                np.testing.assert_allclose(score, float(rows[key]["nse_" + name]), rtol=0, atol=1e-10)
                curves[key + "_" + name] = y
            curves[key + "_reference"] = truth
            before, after = (float(rows[key]["nse_" + name]) for name in ("pre_gn", "gn"))
            pairs.append(dict(case=fam + "_" + case, seed=int(seed.removeprefix("s")), active=active, step=rows[key]["step"],
                              nse_before=before, nse_after=after, change=after-before))
    return curves, pairs


def draw(profiles, audit, out):
    curves, pairs = paired(profiles, audit)
    active = [p for p in pairs if p["active"]]
    if len(active) != 20 or {p["case"] for p in active} != set(CASES):
        raise ValueError("Update the panel design for a different active set")
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(out / "main_profiles.npz", **curves)
    with (out / "paired_nse.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    ink, blue, rust = "#192c3e", "#176898", "#c24619"
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
                         "axes.labelcolor": ink, "axes.edgecolor": "#748795", "xtick.color": ink,
                         "ytick.color": ink, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.1), sharex=True, sharey=True)
        fig.subplots_adjust(left=.102, right=.975, bottom=.16, top=.81, hspace=.48, wspace=.115)
        x = curves["x_m"] / 1000
        fig.text(.054, .949, "Roughness before and after the Gauss–Newton correction",
                 fontsize=15, weight="bold")
        for i, (ax, name) in enumerate(zip(axes.flat, CASES)):
            group = [p for p in active if p["case"] == name]
            assert sorted(p["seed"] for p in group) == list(SEEDS)
            keys = ["fr_" + name + "_s" + str(s) for s in SEEDS]
            truth = curves[keys[0] + "_reference"]
            for k in keys:
                np.testing.assert_array_equal(curves[k + "_reference"], truth)
            for suffix, label, color in [("_pre_gn", "Selected checkpoint", blue),
                                         ("_gn", "After GN", rust)]:
                runs = np.stack([curves[k + suffix] for k in keys])
                ax.fill_between(x, runs.min(0), runs.max(0), color=color, alpha=.15, lw=0)
                ax.plot(x, runs.mean(0), label=label, color=color, lw=2.1)
            ax.plot(x, truth, color=ink, label="Reference", dashes=(4, 2), lw=1.45)
            ax.set(xlim=(3.3, 5.1), xticks=[3.4, 3.8, 4.2, 4.6, 5.0], ylim=(.022,.159),
                   yticks=[.03, .06, .09, .12, .15])
            ax.grid(axis="y", color="#cfdbe2", lw=.6)
            ax.set_axisbelow(True)
            title = name[2:].capitalize() + (" Gaussian" if name[0] == "g" else " Square")
            ax.text(0, 1.15, f"({chr(97 + i)})   {title}", transform=ax.transAxes, weight="bold", fontsize=11)
            a, b = [np.mean([p["nse_" + stage] for p in group]) for stage in ("before", "after")]
            improved = sum(p["change"] > 0 for p in group)
            ax.text(0, 1.035, f"Mean NSE   {a:.3f}  →  {b:.3f}", transform=ax.transAxes)
            ax.text(1, 1.035, f"{improved}/5 improved", transform=ax.transAxes, ha="right")
        axes[0,0].legend(loc="lower center", bbox_to_anchor=(1.06, 1.305), ncol=3, frameon=False,
                         handlelength=3.4, columnspacing=2.4, borderaxespad=0)
        fig.text(.026, .495, r"Manning's $n$  (s m$^{-1/3}$)", rotation=90, ha="center", va="center")
        fig.text(.535, .088, "Channel distance (km)", ha="center")
        fig.text(.054, .042, "Lines show five-seed means. Shading spans the seed range. NSE uses the full 10 km reach.",
                 fontsize=8.9)
        fig.text(.054, .017, "GN was inactive in all 20 Standard and Flat runs. Both estimates precede smoothing and amplitude fitting.",
                 fontsize=8.9)
        for ext in ("png", "pdf"):
            fig.savefig(out / ("gn_main40." + ext), dpi=185)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    draw(a.profiles, a.audit, a.out)
