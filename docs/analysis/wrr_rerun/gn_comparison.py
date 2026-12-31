"""Plot a seed-42 Sharp case from one verified archive before and after terminal fitting."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt

from workflow import digest, read, verify
from collect import audit, table


def compare(run, out):
    meta = verify(run)
    cfg = meta["config"]
    if cfg["seed"] != 42 or cfg["case"] != "sharp" or meta["noise_protocol"] != "station-v2":
        raise ValueError("Expected a Sharp station-v2 run at seed 42")
    with np.load(run / "data/anchor.npz") as a:
        x, truth, pre = a["x"], a["reference"], a["n"]
    np.testing.assert_array_equal(np.load(run / "data/n_pred_pre_gn.npy"), pre)
    curves, rows = [], []
    for alpha in (0., .15, .25, .35):
        folder = run / "post" / f"a{alpha:g}_fit"
        m = read(folder / "post_manifest.json")
        if (read(folder / "post_status.json")["status"] != "complete" or m["alpha"] != alpha
                or not m["fit"] or m["threshold"] != .775 or m["delta"] != .10
                or m["anchor_sha256"] != meta["anchor_sha256"]
                or m["observations_sha256"] != meta["observations_sha256"]
                or m["training_sha256"] != digest(run / "artifacts.json")
                or any(digest(folder / k) != v for k, v in m["files"].items())):
            raise ValueError(f"Changed GN branch at {alpha}")
        y = np.load(folder / "n_pred_gn.npy")
        final = np.load(folder / "n_pred.npy")
        if not alpha:
            np.testing.assert_array_equal(y, pre)
        values = [audit.nse(truth, n) for n in (y, final)]
        recorded = read(folder / "metrics.json")
        np.testing.assert_allclose(values, [recorded[stage]["nse"] for stage in ("gn", "final")],
                                   atol=1e-7, rtol=0)
        rows.append(dict(alpha=alpha, gn=m["active"], smooth=m["gated"], scale=m["s"],
                         nse_before_fit=values[0], nse_after_fit=values[1],
                         anchor=m["anchor_sha256"], observations=m["observations_sha256"]))
        curves.append((y, final))
    out.mkdir(exist_ok=False, parents=True)
    table(out / "branches.csv", rows)
    np.savez(out / "branches.npz", x=x, truth=truth, pre=pre, profiles=curves,
             steps=np.array([r["alpha"] for r in rows]))
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 8.3, "axes.linewidth": .65,
                         "axes.spines.right": False, "axes.spines.top": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), sharey=True)
        fig.subplots_adjust(left=.097, right=.98, top=.77, bottom=.19, wspace=.105)
        title = cfg["anomaly_type"].capitalize()
        fig.suptitle(f"Sharp {title}   /   seed 42   /   same training checkpoint",
                     y=.965, fontsize=11, fontweight="bold")
        for j, (ax, label) in enumerate(zip(axes, ("a   Before terminal fit", "b   After terminal fit"))):
            ax.set_title(label, loc="left", fontsize=9, pad=8)
            ax.axvline(4.2, color="#becad1", ls=":", lw=.7)
            ax.plot(x/1000, truth, "--", lw=1.6, label="Reference", color="#1a2024", zorder=6)
            for i, r in enumerate(rows):
                name = "No GN" if not i else f"α = {r['alpha']:.2f}"
                name += f"    {r['nse_after_fit' if j else 'nse_before_fit']:.3f}"
                ax.plot(x/1000, curves[i][j], label=name,
                        lw=1.85 if i==2 else 1.25, zorder=5 if i==2 else 3,
                        ls=("-", "-.", "-", ":")[i],
                        color=("#707783", "#168776", "#d44b2d", "#425d9d")[i])
            ax.set(xlim=(3.3, 5.1), xticks=[3.4, 3.8, 4.2, 4.6, 5.0], xlabel="Channel distance (km)")
            ax.set_ylim(bottom=.026)
            ax.grid(axis="y", lw=.45, alpha=.28)
            ax.legend(title="Full-reach NSE", frameon=False, fontsize=7, title_fontsize=7.5,
                      loc="upper right", handlelength=2.2, borderaxespad=0)
        axes[0].set_ylabel(r"Manning's $n$ (s m$^{-1/3}$)")
        for ext in ("png", "pdf"):
            fig.savefig(out / f"gn_comparison.{ext}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    compare(a.run.resolve(), a.out)
