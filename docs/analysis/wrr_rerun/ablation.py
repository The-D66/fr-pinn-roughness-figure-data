"""WRR Figure 9. Separate fitted metrics, pre-fit network diagnostics and paired forward errors."""

import json
from itertools import product
import sys
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from collect import U2, audit, table
from paper_tables import rows
from paper_figures import SEEDS

sys.path.insert(0, str(U2 / "analysis"))
import make_fig7_b_unit_removal as units
import make_position_geometry as geometry
import u2_figure_common as C

BASE = "fr_g_standard_s42"
MLP = "fr_u2b_b_a010_g_std_s42"
KEYS = [BASE, MLP, "fr_u2b_b_a100_g_std_s42", "fr_u2b_b_a001_g_std_s42"]
NAMES = ["Full", "MLP (b1,b2)", "w/o FFE (c1–c5)", "Joint"]
SUBSET = {6750, 7500, 8000}


def paired_scores(records, historical=False):
    paired = {}
    for r in records:
        key = (int(r["state_layers"]), r["input_mode"], int(r["seed"]))
        if key in paired:
            raise ValueError(f"Duplicate forward run {key}")
        q = float(r["q_rmse_m2_s"])
        if historical:
            # Only the legacy CSV used this label for *total* discharge.
            q /= 15
        elif float(r["width_m"]) != 15 or not np.isclose(15*q, float(r["Q_rmse_m3_s"]),
                                                         rtol=1e-12, atol=0):
            raise ValueError("Incorrect discharge units")
        paired[key] = [float(r["h_rmse_cm"]) / 100, q]
    scores = np.array([[[paired[d, m, s] for s in SEEDS] for m in ("raw", "fourier")]
                       for d in (1, 2, 4)])
    if len(paired) != 30 or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Invalid forward pairs")
    tests = []
    for i, variable in enumerate(("h", "q")):
        for depth, group in zip((1, 2, 4), scores):
            raw, ffe = group[:, :, i]
            diff = ffe - raw
            # Enumerate the sign distribution. Omit zeros and keep midranks for ties.
            values = diff[diff != 0]
            ranks = rankdata(abs(values))
            signed = np.sign(values) @ ranks
            null = np.array(list(product((-1, 1), repeat=len(values)))) @ ranks
            tests.append(dict(variable=variable, layers=depth, raw_median=np.median(raw),
                              ffe_median=np.median(ffe), n_improved=int((diff < 0).sum()),
                              median_diff=np.median(diff), n_nonzero=len(values),
                              p=np.mean(abs(null) >= abs(signed))))
    return scores, tests


def unit_effect(name, x, data, curves):
    """Reconstruct each hidden contribution before amplitude scaling; verify the saved profile."""
    key = BASE if name == "RBF" else MLP
    with np.load(data / (key + "_weights.npz")) as weights:
        head = {k.removeprefix("param_net."): weights[k].astype(float)
                for k in weights if k.startswith("param_net.")}
    if name == "RBF":
        projection = data / (key + "_gn_projection.npz")
        if projection.exists():
            with np.load(projection) as p:
                bias = p["raw_base"].item()
                w, centers, sigma = p["weights"], p["centers_m"], p["sigmas_m"]
        else:
            bias = head["raw_base"].item()
            w = head["weights"]
            centers = 10000 * head["centers_buffer"].ravel()
            sigma = 10000 * head["sigmas"].ravel()
        if w.shape != (3, 200):
            raise ValueError("Unexpected RBF architecture")
        terms = w[:, :, None] * np.exp(-.5 * ((x - centers[:, None]) / sigma[:, None, None])**2)
        terms = terms.reshape(-1, x.size)
    else:
        hidden = x[:, None]/10000
        for layer in (0, 2):
            hidden = np.tanh(hidden @ head[f"net.{layer}.weight"].T + head[f"net.{layer}.bias"])
        terms = (hidden * head["net.4.weight"]).T
        bias = head["net.4.bias"].item()
    z = bias + terms.sum(0)
    full = .03 + .22*expit(z)
    np.testing.assert_allclose(full, curves[key + "_gn"], atol=2e-7, rtol=0, err_msg=key)
    return full, 220 * (expit(z) - expit(z - terms))


def fourier(records, subset=False):
    sites = [m for m in geometry.POSITIONS if not subset or m not in SUBSET]
    source = {(r["mu"], r["seed"]): r for r in records}
    if len(source) != len(records) or set(source) != set(product(sites, SEEDS)):
        raise ValueError("Missing or repeated Fourier diagnostics")
    summaries, features = [], []
    for s in SEEDS:
        matrix = source[sites[0], s]["B"]
        f = abs(np.asarray(matrix)[0])
        spatial = f >= .05
        high = f >= np.quantile(f[spatial], .75)
        for x in sites:
            r = source[x, s]
            if not np.array_equal(r["B"], matrix):
                raise ValueError("Different frequency matrices for seed " + str(s))
            weights = np.asarray(r["W1_norm"]).reshape(2, 64).sum(0)
            weights /= weights.mean()
            top = np.argsort(weights)[-16:]
            d = np.full(64, np.inf)
            d[spatial] = abs(x - C.nearest_crest_m(f[spatial], x))
            aligned = d <= np.quantile(d[spatial], .25)
            rho = spearmanr(weights[spatial], d[spatial]).statistic
            high_rho = spearmanr(weights[high], d[high]).statistic
            if not np.isfinite([rho, high_rho]).all():
                raise ValueError("Constant ranks or nonfinite weights")
            summaries.append(dict(mu=x, seed=s, rho=rho, high_rho=high_rho,
                                  high=high.sum(), aligned_high=(high & aligned).sum(),
                                  top_high=high[top].sum(), top_aligned=aligned[top].sum(),
                                  top_both=(high & aligned)[top].sum()))
            features.extend(dict(mu=x, seed=s, feature=j, freq=f[j], distance=d[j],
                                 weight=weights[j], high=int(high[j]), aligned=int(aligned[j]))
                            for j in np.flatnonzero(spatial))
    return summaries, features


def fourier_groups(records):
    groups = []
    for region in ("all", "upstream", "downstream"):
        take = [r for r in records if region == "all" or (r["mu"] < 6750) == (region == "upstream")]
        n = len(take)
        total = lambda k: sum(r[k] for r in take)
        groups.append(dict(group=region, runs=n, fraction_high=total("high")/(64*n),
                           fraction_top_high=total("top_high")/(16*n),
                           fraction_top_both=total("top_both")/(16*n),
                           fraction_high_aligned=total("aligned_high")/total("high"),
                           negative=sum(r["high_rho"] < 0 for r in take),
                           median_rho=np.median([r["high_rho"] for r in take])))
    return groups


def architecture(fig, fits):
    for i, (key, title) in enumerate(zip(("nse", "accuracy", "error"),
            ("Roughness NSE", "Peak amplitude accuracy", "Location error (m)"))):
        ax = fig.add_axes([.135 + i*.279, .923, .244, .057])
        values = np.array([r[key] for r in fits])
        if i == 2:
            if np.min(values) <= 0:
                raise ValueError("Check log scale for zero distances")
            ax.set_xscale("log")
            ax.set_xlim(max(6500, values.max()*1.2), min(6, values.min()*.45))
            ax.set_xticks([1000, 100, 10], ["1000", "100", "10"])
        else:
            ax.set_xlim(min(-.07, values.min()-.08), max(1., values.max()+.07))
        ax.set_yticks(range(4), NAMES if not i else [])
        ax.set_ylim(3.5, -.5)
        ax.tick_params(axis="y", length=0)
        for j, value in enumerate(values):
            color = "black" if j == 0 else "#ed5b70"
            ax.hlines(j, ax.get_xlim()[0], value, color=color, lw=.9)
            ax.plot(value, j, "o", color=color, ms=4)
        ax.set_title(f"(a{i+1}) {title}", loc="left", pad=2.5)


def alignment(fig, runs, features):
    axis = fig.add_axes([.135, .275, .802, .285])
    axis.set_title("(c1) Fourier feature alignment", loc="left", pad=3)
    d = np.array([f["distance"]/1000 for f in features])
    w = np.array([f["weight"] for f in features])
    inside = d <= 10
    rho = spearmanr(d[inside], w[inside]).statistic
    # Scatter inside the reach. Include overflow in a separate summary bin.
    axis.scatter(d[inside], w[inside], color="#4088ad", s=4, lw=0, alpha=.22, rasterized=True)
    axis.axhline(1, color=".6", lw=.5, ls=":")
    axis.axvline(10, color=".6", lw=.5, ls=":")
    bins = np.minimum(np.floor(d), 10).astype(int)
    bins[d == 10] = 9
    xs, q = [], []
    for i in range(11):
        if (bins == i).any():
            xs.append(i+.5)
            q.append(np.quantile(w[bins == i], [.25, .5, .75]))
    lo, mid, hi = np.array(q).T
    axis.errorbar(xs, mid, [mid-lo, hi-mid], fmt="D-", color="#283847", mfc="white",
                  lw=.85, ms=3.5, capsize=2, label="Median and interquartile range")
    axis.legend(loc="upper left", fontsize=6.8, frameon=False)
    axis.set(xlim=(0, 11.05), ylim=(0, max(2.6, 1.12*w.max())), ylabel="Relative first-layer weight",
             xlabel="Distance to nearest FFE extremum (km)")
    axis.set_xticks([0, 2, 4, 6, 8, 10, 10.5], ["0", "2", "4", "6", "8", "10", ">10"])
    axis.text(.015, .035, rf"Pooled $\rho$ = {rho:.3f} (≤10 km)", transform=axis.transAxes, fontsize=7)
    centers = sorted({r["mu"] for r in runs})
    x = np.array(centers)/1000
    def by_site(field):
        return np.array([[r[field] for r in runs if r["mu"] == m] for m in centers])
    # One correlation per site and training seed. Use all spatial pairs within a run.
    inset = axis.inset_axes([.575, .625, .395, .35])
    rhos = by_site("rho")
    inset.axhline(0, lw=.55, color=".65", ls=":", zorder=0)
    inset.scatter(np.repeat(x, 5), rhos.ravel(), s=6.5, color="#79a8c5", lw=0, zorder=2)
    inset.plot(x, np.median(rhos, axis=1), "D-", color="#174a73", ms=3., lw=.8, zorder=3)
    inset.set(xlim=(0, 10), ylim=(-1., .06), yticks=[-1, -.75, -.5, -.25, 0],
              xticks=np.arange(0,11,2))
    inset.set_xlabel("Anomaly center (km)", fontsize=7, labelpad=.7)
    inset.set_ylabel(r"Spearman $\rho$", fontsize=7, labelpad=1.)
    inset.tick_params(labelsize=6.5, length=2, pad=1.6)
    inset.legend([Line2D([],[],color="#79a8c5",ls="",marker="o",ms=3.),
                  Line2D([],[],color="#174a73",ls="-",lw=.8,marker="D",ms=3.)],
                 ["Run", "Median"],fontsize=6.5,loc="upper center",ncol=2,frameon=False,
                 borderaxespad=.3,handlelength=1.4,handletextpad=.35,columnspacing=1.1)
    return dict(pooled_rho=rho, within_10_km=int(inside.sum()), overflow=int((~inside).sum()),
                runs=int(rhos.size), negative=int((rhos<0).sum()), median_rho=float(np.median(rhos)),
                range_rho=[float(rhos.min()),float(rhos.max())])


def paired_panel(fig, scores, tests):
    colors = ["#a22473", "#f46146"]
    for k, title in enumerate(("Depth", "Unit discharge")):
        left = .116 + k*.461
        ax = fig.add_axes([left, .051, .19, .158])
        dx = fig.add_axes([left+.272, .051, .094, .158])
        ax.set_title(f"(c{2*k+2}) {title}", loc="left", pad=4)
        ax.legend(handles=[Line2D([], [], ls="", marker="s", ms=5, color=c,
                                  label=n, mfc="white") for c, n in zip(colors, ("Raw", "FFE"))],
                  loc="upper right", frameon=False, fontsize=7, borderaxespad=.6,
                  handlelength=1., handletextpad=.35, labelspacing=.4)
        dx.set_title(f"(c{2*k+3})", loc="left", pad=4)
        vals = scores[:, :, :, k]
        lo, hi = np.min(vals), np.max(vals)
        height = max(hi-lo, .001)
        ax.set_ylim(max(0, lo-height*.09), hi+height*.35)
        dx.axhline(0, color=".55", ls=":", lw=.65)
        for j in range(3):
            raw, ffe = vals[j]
            jitter = np.linspace(-.085, .085, 5)
            for index, (color, y) in enumerate(zip(colors, (raw, ffe))):
                pos = j+1+(index-.5)*.35
                ax.boxplot(y, positions=[pos], widths=.29, manage_ticks=False, showfliers=False,
                           boxprops=dict(color=color), whiskerprops=dict(color=color),
                           capprops=dict(color=color), medianprops=dict(color=color))
                ax.scatter(pos+jitter, y, s=6, edgecolors=color, facecolors="white", lw=.52, zorder=3)
            p = tests[3*k+j]["p"]
            y = max(raw.max(), ffe.max()) + .09*height
            ax.plot([j+.82, j+.82, j+1.18, j+1.18], [y-.02*height, y, y, y-.02*height],
                    lw=.6, color="k")
            ax.text(j+1, y+.018*height, f"$p$={p:g}", ha="center", va="bottom", fontsize=6.25)
            dx.scatter(j+1+jitter, ffe-raw, color="#86a8c4", s=6.5, lw=0)
            dx.scatter(j+1, np.median(ffe-raw), color="#22394a", marker="D", s=14, lw=0)
        unit = "m" if not k else r"m$^2$ s$^{-1}$"
        ax.set_ylabel(f"RMSE ({unit})", labelpad=2.2)
        dx.set_ylabel(f"ΔRMSE ({unit})", labelpad=1.7)
        for a in (ax, dx):
            a.set(xlim=(.5, 3.5), xticks=[1, 2, 3], xticklabels=["1", "2", "4"])
            a.set_xlabel("Layers", labelpad=1.5)
            a.tick_params(labelsize=6.8, pad=1.8)


def draw(out, data):
    historical = data is None
    C.use_style()
    records = rows(U2 / "analysis/fig8c_5seed/per_seed.csv" if historical else data / "per_seed.csv")
    scores, tests = paired_scores(records, historical)
    table(out / "paired_forward.csv", tests)
    source = U2 / "data/ffe_u2e/ffe_u2e_weights.jsonl" if historical else data / "ffe_all.jsonl"
    entries = [json.loads(line) for line in source.read_text().splitlines()]
    runs, features = fourier(entries, historical)
    table(out / "fourier_runs.csv", runs)
    table(out / "fourier_features.csv", features)
    table(out / "fourier_groups.csv", fourier_groups(runs))
    if not historical:
        subset = [r for r in runs if r["mu"] not in SUBSET]
        table(out / "fourier_original_15_sites.csv", fourier_groups(subset))
    fig = plt.figure(figsize=(170*C.MM, 211*C.MM))
    if historical:
        profiles = [np.load(U2 / "data/b" / f"u2b_{suffix}_g_std_s42_npred.npy").ravel()
                    for suffix in ("base", "b_a010", "b_a100", "b_a001")]
        effects = {name: units.removal(name, audit.X) for name in ("RBF", "MLP")}
    else:
        with np.load(data / "profiles.npz") as curves:
            profiles = [curves[key] for key in KEYS]
            effects = {name: unit_effect(name, audit.X, data, curves) for name in ("RBF", "MLP")}
    fits = []
    for key, y in zip(KEYS, profiles):
        m = audit.metric_row(audit.reference(), y, .05, False)
        fits.append(dict(id=key, nse=m[0], accuracy=m[3], error=m[5]))
    table(out / "ablation_fit.csv", fits)
    architecture(fig, fits)
    with patch.object(units, "removal", lambda name, x: effects[name]):
        units.draw_unit_removal(fig, bottom_mm=122, edges_mm=(22.95, 159.29), heat_height_mm=29.5)
    np.savez(out / "unit_removal.npz", x_m=audit.X, rbf=effects["RBF"][1], mlp=effects["MLP"][1])
    pooled = alignment(fig, runs, features)
    (out / "fourier_pooled.json").write_text(json.dumps(pooled, indent=2) + "\n")
    paired_panel(fig, scores, tests)
    if historical:
        fig.text(.5, .004, "Archive check only · 15 sites with individual weights",
                 ha="center", fontsize=6.3, color=".4")
    for ext, dpi in ((".pdf", 350), (".png", 600), ("_preview.png", 150)):
        fig.savefig(out / ("fig9_ablation_scatter" + ext), dpi=dpi,
                    bbox_inches=fig.bbox_inches, facecolor="white")
    plt.close(fig)
