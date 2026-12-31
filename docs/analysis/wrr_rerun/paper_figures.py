"""Stage WRR plots, including data for checking the numeric text. No paper files are touched."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from collect import HERE, U2, table
from workflow import ROOT, digest, es_variants
from paper_tables import rows

sys.path[:0] = [str(ROOT / "plot"), str(U2), str(HERE.parent / "wrr_figs")]
SEEDS = (42, 43, 44, 48, 49)
CASES = ("flat", "standard", "sharp", "extreme")
SCALES = [2, 6, 8, 10, 20, 25, 50]


def index(records):
    by_id = {row["id"]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate plot record")
    return by_id


def settings(metrics, extras):
    """One record per plotted ordinate, without rounding intermediate inputs."""
    main = index(metrics)
    add = index(extras)
    required = set()
    for case in ("standard", "sharp"):
        base = f"es_g_{case}_s42"
        for tag, override in es_variants(base + "_c2").items():
            name = base + "_" + tag
            row = add[name]
            spec = dict(da_prior_corr_sigma=2, da_ensemble_size=100,
                        da_n_alpha=8, da_prior_std=.015)
            spec.update(override)
            if (int(row["seed"]) != 42 or row["case"] != case or row["variant"] != tag
                    or list(spec.values()) != [float(row[k]) for k in
                                               ("corr", "members", "updates", "prior_std")]):
                raise ValueError(f"Unexpected S2 screen settings for {name}")
            required.add(name)
    if set(add) != required or set(add).intersection(main):
        raise ValueError("Mismatched ES-MDA parameter screen")
    source = {**main, **add}
    points = []

    def emit(panel, case, x, field, ids):
        values = [float(source[k][field]) for k in ids]
        if not np.isfinite(values).all():
            raise ValueError("Invalid data for " + str(ids))
        points.append(dict(panel=panel, case=case, x=x, y=np.mean(values),
                           metric=field, inputs="|".join(ids)))

    for weight in (10, 30, 100):
        key = "var_g_standard_s42" + ("" if weight == 30 else f"_lam{weight}")
        emit("a", "g_standard", weight, "raw_nse", [key])
    for family in ("g", "s"):
        for scale in CASES:
            case = f"{family}_{scale}"
            if scale in ("sharp", "extreme"):
                for weight in (5, 10, 20):
                    key = f"var_{case}_s42" + ("" if weight == 10 else f"_lam{weight}")
                    emit("b", case, weight, "gated_nse", [key])
                    emit("c", case, weight, "gated_first_max_m", [key])
            for width in (2, 50):
                suffix = "_c2" if width == 2 else ""
                emit("d", case, width, "gated_nse",
                     [f"es_{case}_s{seed}{suffix}" for seed in SEEDS])
    for case in ("g_standard", "g_sharp"):
        for width in SCALES:
            key = f"es_{case}_s42" + ("" if width == 50 else f"_c{width}")
            emit("e", case, width, "raw_nse", [key])
    for panel, variants in [
        ("f", [(100, "c2"), (200, "ne200"), (400, "ne400")]),
        ("g", [(2, "a2"), (4, "a4"), (8, "c2")]),
        ("h", [(.008, "p08"), (.015, "c2"), (.03, "p30")]),
    ]:
        for value, tag in variants:
            emit(panel, "g_standard", value, "raw_nse", ["es_g_standard_s42_" + tag])
    return points


def baseline(si, points):
    fig, grid = plt.subplots(2, 4, figsize=(si.AGU_FULL_W, 3.55), layout="constrained")
    axes = grid.ravel()
    selected = [30, 10, 10, 50, 50, 100, 8, .015]
    names = ["Standard", "Narrow cases", "Narrow cases", "All cases",
             "Filter width (m)", "Ensemble size", "DA steps", "Prior s.d."]
    for i, (ax, title, ref) in enumerate(zip(axes, names, selected)):
        panel = "abcdefgh"[i]
        si.title(ax, i, title)
        data = [row for row in points if row["panel"] == panel]
        for case in dict.fromkeys(r["case"] for r in data):
            square = case.startswith("s_")
            scale = case[2:]
            curve = [row for row in data if row["case"] == case]
            levels = [row["x"] for row in curve]
            idx = levels.index(ref)
            color = si.C_DA if i < 3 and not square else si.C_ES
            marker = "D" if scale == "extreme" else "o"
            dashed = square or (i == 4 and scale == "sharp")
            if i in (3, 4):
                levels = np.rint(np.asarray(levels) * 10000 / 399).astype(int)
                if i == 3:
                    marker = ("o", "s", "^", "D")[CASES.index(scale)]
                elif dashed:
                    marker = "^"
            si.sweep(ax, levels, [row["y"] for row in curve], idx, color, marker,
                     "--" if dashed else "-")
    axes[4].tick_params(axis="x", labelrotation=55)
    for ax in axes[:3]:
        ax.set_xlabel("TV weight")
    axes[3].set_xlabel("Filter width (m)")
    for i in (0, 3, 4):
        axes[i].set_ylabel("Raw NSE" if i == 4 else "NSE")
    axes[2].set_ylabel("Peak error (m)")
    si.save(fig, "fig_si_baseline_settings")


def position_arrays(module, metrics):
    runs = {}
    for row in metrics:
        if row["paper"] != "Fig7_8c1" and row["id"] != "fr_g_standard_s" + str(row["seed"]):
            continue
        key = (float(row["mu"]), int(row["seed"]))
        if key in runs or row["method"] != "FR-PINN" or float(row["sigma_m"]) != 300:
            raise ValueError("Invalid position experiment " + str(key))
        runs[key] = (float(row["nse"]), float(row["location_m"]))
    x = np.array(module.POSITIONS)
    values = np.array([[runs[mu, s] for s in SEEDS] for mu in x])
    if len(runs) != 90 or not np.isfinite(values).all() or (values[:, :, 1] < 0).any():
        raise ValueError("Incomplete position scan")
    return x, values


def benchmark_reader(bm, data, stack):
    benchmark = rows(data / "figure6_s5_by_seed.csv")
    columns = ("NSE", "KGE", "RMSE_x1000", "amplitude_accuracy", "location_S9_m")
    scores = {(r["case"], r["method"], int(r["seed"])): [float(r[k]) for k in columns]
              for r in benchmark}
    paired = (data / "paired_nsga.csv").is_file()
    expected = 160 if paired else 144
    if len(benchmark) != expected or len(scores) != len(benchmark):
        raise ValueError(f"Expected {expected} benchmark profiles")
    curves = stack.enter_context(np.load(data / "profiles.npz"))
    np.testing.assert_allclose(curves["x_m"], bm.XG, rtol=0, atol=1e-8)

    def seeds(scale, family, method):
        return SEEDS[:3] if method == "NSGA-II" and not paired else SEEDS

    def profiles(scale, family, method):
        prefix = {"FR-PINN": "fr", "4D-Var": "var", "ES-MDA": "es", "NSGA-II": "nsga"}[method]
        fam = family if method == "NSGA-II" else family[0]
        values, gated = [], []
        for seed in seeds(scale, family, method):
            name = f"{prefix}_{fam}_{scale}_s{seed}"
            y = curves[name]
            if method in ("4D-Var", "ES-MDA"):
                smooth, flag = bm.pass_gate(y)
                y = curves[name + "_smoothed"]
                np.testing.assert_allclose(y, smooth, atol=1e-12, rtol=0)
                gated.append(flag)
            np.testing.assert_allclose(bm.per_seed_metrics(y, scale, family),
                                       scores[family + "_" + scale, method, seed],
                                       rtol=1e-7, atol=1e-7, err_msg=name)
            values.append(y)
        return np.array(values), np.array(gated, bool)

    stack.enter_context(patch.object(bm, "method_seeds", seeds))
    stack.enter_context(patch.object(bm, "final_profiles", profiles))


def paired_search(data):
    """Figure S4, sampled from the kth retained population (including surviving parents)."""
    import make_si_sensitivity as si
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, NullLocator
    colors = [*si.SEED_COLORS, "#228966", "#8E631B"]
    with np.load(data / "nsga_history.npz") as z:
        scores = []
        for family in ("gaussian", "square"):
            for scale in CASES:
                for seed in SEEDS:
                    name = f"nsga_{family}_{scale}_s{seed}"
                    history = z[name + "_knee_f"][9::10]
                    front = z[name + "_front_F"]
                    choice = int(z[name + "_knee_idx"])
                    assert history.shape == (10, 2) and np.all(history > 0)
                    np.testing.assert_array_equal(history[-1], front[choice])
                    scores.append((history, front, choice))
    values = np.stack([item[0] for item in scores])
    times = np.arange(1, 11)
    ticks = [v * 10.**p for p in range(-2, 4) for v in (1, 2, 5)]
    low = max(q for q in ticks if q <= values.min())
    high = min(q for q in ticks if q >= values.max())
    major = [q for q in ticks if low <= q <= high]
    fig, axes = plt.subplots(4, 4, figsize=(si.AGU_FULL_W, 6.9), layout="constrained")
    for i, family in enumerate(("Gaussian", "square")):
        for j, scale in enumerate(si.LEVELS):
            trace, front = axes[2*i, j], axes[2*i+1, j]
            start = (4*i + j) * len(SEEDS)
            for color, (history, points, choice) in zip(colors, scores[start:start + len(SEEDS)]):
                trace.plot(times, history[:, 0], color=color, lw=.95)
                trace.plot(times, history[:, 1], color=color, ls="--", lw=.95)
                front.scatter(*points.T, s=5, color=color, linewidths=0, alpha=.7)
                front.plot(*points[choice], marker="D", ms=4.2, mfc=color, mec="black", mew=.5, zorder=4)
            si.title(trace, 8*i + j, scale + " " + family)
            si.title(front, 8*i + j + 4, "Final front")
            trace.set_yscale("log")
            trace.set_ylim(low / 1.04, high * 1.04)
            trace.set_yticks(major, [f"{t:g}" for t in major])
            trace.yaxis.set_minor_locator(NullLocator())
            trace.set_xticks([1, 5, 10])
            trace.set_xlabel("Evaluations (×1,000)")
            front.set_xlabel(r"Depth RMSE / $\sigma_h$")
            front.xaxis.set_major_locator(MaxNLocator(nbins=3))
            front.yaxis.set_major_locator(MaxNLocator(nbins=4))
            front.margins(x=.1, y=.1)
            if j == 0:
                trace.set_ylabel("Scaled RMSE")
                front.set_ylabel(r"Velocity RMSE / $\sigma_u$")
    handles = [Line2D([], [], marker="o", ls="", ms=4, color=c, label=f"Seed {s}")
               for s, c in zip(SEEDS, colors)]
    handles.extend(Line2D([], [], color="black", ls=ls, label=name, lw=1.)
                   for ls, name in (("-", "Depth"), ("--", "Velocity")))
    handles.append(Line2D([], [], color="black", marker="D", ms=4., ls="", label="Selected"))
    fig.legend(handles=handles, loc="outside lower center", ncol=8, frameon=False,
               handletextpad=.4, columnspacing=.9, handlelength=1.4, fontsize=7)
    si.save(fig, "fig_si_nsga_search")


def render(out, data, choices):
    data = data or ROOT / "data"
    figures = out / "figures_u2"
    figures.mkdir()
    # Matplotlib caches math-text measurements across font changes. Keep Figure 6
    # (Helvetica) separate from Figure 4 (Times), regardless of rendering order.
    if choices & {"1", "6", "S5"} and "4" in choices:
        benchmark = sorted(choices & {"1", "6", "S5"})
        with tempfile.TemporaryDirectory(dir=out) as temp:
            target = Path(temp) / "benchmark"
            mode = ["--data", str(data)]
            subprocess.run([sys.executable, "-B", __file__, str(target), *mode, "--figures", *benchmark],
                           check=True)
            for f in target.iterdir():
                if f.name != "figure_manifest.json":
                    f.rename(out / f.name)
        choices = choices - set(benchmark)
    if choices & {"1", "6", "S5"}:
        import make_fig_merged_comprehensive as bm
        import make_diagnostic_spread as spread
        if bm.ARM != "si" or not bm.USE_GATE:
            raise ValueError("Expected the same-rule benchmark")
        with ExitStack() as stack, mpl.rc_context():
            mpl.rcdefaults()
            stack.enter_context(patch.object(bm, "SCRIPT_DIR", str(out)))
            stack.enter_context(patch.object(spread, "__file__", str(out / "spread.py")))
            benchmark_reader(bm, data, stack)
            if "1" in choices:
                import make_workflow_diagnosis as diagram
                stack.enter_context(patch.object(diagram.C, "FIGDIR", figures))
                diagram.main()
            if "6" in choices:
                bm.main()
            if "S5" in choices:
                results = {(f, s): spread.case_metrics(s, f) for f in bm.TYPES for s in bm.SCALES}
                spread.main(results)
    if "3" in choices:
        import make_fig_wrr03_heatmap_u2 as heat
        with ExitStack() as stack, mpl.rc_context():
            stack.enter_context(patch.object(heat, "OUTDIR", str(out)))
            link = out / "data"
            link.symlink_to(data, target_is_directory=True)
            stack.callback(link.unlink)
            stack.enter_context(patch.object(heat, "find_run", lambda: str(out)))
            heat.main()
        for ext in (".pdf", ".png"):
            (out / ("fig03_heatmap_h_q_u2" + ext)).rename(out / ("fig_heatmap_h_q" + ext))
    if "4" in choices:
        import make_fig_wrr04_convergence_u2 as conv
        with ExitStack() as stack, mpl.rc_context():
            stack.enter_context(patch.object(conv, "OUTDIR", str(out)))
            stack.enter_context(patch.object(conv, "RUN", str(data)))
            stack.enter_context(patch.object(conv, "TIMES_TSV", str(data / "u2d_cycle_times.tsv")))
            conv.main()
        for ext in (".pdf", ".png"):
            (out / ("fig04_convergence_u2" + ext)).rename(out / ("fig_convergence" + ext))
    if "7" in choices:
        import make_position_geometry as geom
        with ExitStack() as stack, mpl.rc_context():
            x, values = position_arrays(geom, rows(data / "profile_metrics.csv"))
            stack.enter_context(patch.object(geom, "ROOT", out))
            stack.enter_context(patch.object(geom, "load_position_runs", lambda: (x, values)))
            geom.main()
            np.savez(out / "position_metrics.npz", centers=x, values=values, seeds=SEEDS)
    if "8" in choices:
        if not (data / "supplement_s11_runs.csv").is_file():
            raise ValueError("Figure 8 requires --data with both measured noise levels")
        with mpl.rc_context():
            mpl.rcdefaults()
            import measurement_noise
            measurement_noise.draw(out, data)
    if "9" in choices:
        import ablation
        with mpl.rc_context():
            mpl.rcdefaults()
            ablation.draw(out, data)
    if choices & {"S1", "S2", "S3", "S4"}:
        import make_si_sensitivity as si
        with ExitStack() as stack, mpl.rc_context():
            mpl.rcdefaults()
            si.use_style()
            stack.enter_context(patch.object(si, "PAPER", out))
            if "S3" in choices:
                si.nsga_settings(data / "nsga_sensitivity.csv")
            if "S4" in choices:
                paired_search(data)
            if "S1" in choices:
                si.fr_figure(data / "fr_sensitivity_s42.csv")
            if "S2" in choices:
                points = settings(rows(data / "profile_metrics.csv"), rows(data / "es_screen_s42.csv"))
                table(out / "s2_points.csv", points)
                baseline(si, points)
    for f in figures.iterdir():
        f.rename(out / f.name)
    figures.rmdir()
    plt.close("all")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--archived", action="store_true", help="Use the bundled release data")
    source.add_argument("--data", type=Path)
    valid = ("1", "3", "4", "6", "7", "9", "S1", "S2", "S5")
    ap.add_argument("--figures", choices=(*valid, "8", "S3", "S4"), nargs="+", default=valid)
    a = ap.parse_args()
    data = (a.data or ROOT / "data").resolve(strict=True)
    if not (data / "COMPLETE").is_file():
        ap.error("Only full campaign exports are accepted")
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    render(output, data, set(a.figures))
    summary = dict(source=str(data), figures=a.figures,
                   sha256={str(p.relative_to(output)): digest(p)
                           for p in sorted(output.rglob("*")) if p.is_file()})
    (output / "figure_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
