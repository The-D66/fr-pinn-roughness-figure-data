"""Build a separate figure and table data package. Never write into a paper tree."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import s10_block
from workflow import (
    HERE,
    SRC,
    plan,
    read,
    load_result,
    verify,
    digest,
    timed,
    timing_record,
    es_variants,
)

sys.path.insert(0, str(HERE.parent / "metrics"))
import recheck as audit

if not hasattr(np, "trapezoid"):
    # The historical audit uses the NumPy 2 name. Change only its private module binding.
    from types import SimpleNamespace

    audit.np = SimpleNamespace(**vars(np), trapezoid=np.trapz)

U2 = HERE.parent / "noise_sweep/u2"
SI = U2 / "data/si"
METRICS = [
    "NSE",
    "KGE",
    "RMSE_x1000",
    "amplitude_accuracy",
    "location_S9_m",
    "first_max_m",
    "location_pred_threshold_m",
    "peak_ratio",
    "width_ratio",
]
X = audit.X


def table(file, rows, delimiter=","):
    if not rows:
        return
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=delimiter, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summary(data, keys, columns, size):
    groups = defaultdict(list)
    for row in data:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for label, rows in groups.items():
        count = size(label)
        if len({r["seed"] for r in rows}) != count or len(rows) != count:
            raise ValueError(("Incomplete group", label))
        obj = dict(zip(keys, label))
        obj["runs"] = len(rows)
        for k in columns:
            vals = [r[k] for r in rows]
            obj[k] = np.mean(vals)
            obj[k + "_sd"] = np.std(vals, ddof=1)
        result.append(obj)
    return result


def publish(out, main, matrix, *, paired=False):
    s9 = summary(main, ["case", "method"], METRICS, lambda k: 3 if k[1] == "NSGA-II" and not paired else 5)
    s10 = summary(matrix, ["amplitude", "sigma_m"], ["first_max_m", "width_ratio"], lambda _: 3)
    if len(s9) != 32 or len(s10) != 16:
        raise ValueError("Incomplete tables")
    for method in audit.METHODS:
        vals = [r for r in s9 if r["method"] == method]
        mean = dict(case="mean", method=method, runs=sum(r["runs"] for r in vals))
        mean.update({k: np.mean([r[k] for r in vals]) for k in METRICS})
        s9.append(mean)
    table(out / "table_s9.csv", s9)
    table(out / "table_s10.csv", s10)
    table(out / "figure6_s5_by_seed.csv", main)
    table(out / "s10_by_seed.csv", matrix)


def baseline(out, y):
    truth = audit.reference()
    error = y - truth
    vals = audit.metric_row(truth, y, 0.05, False)
    table(
        out / "table3_standard_gaussian.csv",
        [
            dict(
                method="FR-PINN",
                seed=42,
                RMSE=np.sqrt(np.mean(error**2)),
                MAE=np.mean(abs(error)),
                NSE=vals[0],
                KGE=vals[1],
                first_max_m=vals[5],
                peak_abs=abs(y.max() - truth.max()),
            )
        ],
    )


def score(t, cfg, raw, final, main, matrix):
    a, mu, sd = cfg["physics_bumps"][0]
    seed = int(t["seed"])
    fam = cfg["anomaly_type"]
    truth = audit.reference(mu, a, sd, fam)
    if t["paper"] == "Fig6_S9":
        row = dict(case=fam + "_" + cfg["case"], method=t["method"], seed=seed)
        y = audit.smooth_if_needed(final) if t["method"] in ("4D-Var", "ES-MDA") else final
        row.update(zip(METRICS, audit.metric_row(truth, y, a, sd == 1000)))
        main.append(row)
    if (
        t["method"] == "FR-PINN"
        and fam == "gaussian"
        and seed in (42, 43, 44)
        and t["paper"] in ("S10", "Fig6_S9")
    ):
        m = audit.metric_row(truth, raw, a, False)
        matrix.append(dict(amplitude=a, sigma_m=sd, seed=seed, first_max_m=m[5], width_ratio=m[8]))


def sensitivity(rows):
    # Every primary setting is the exact same run as its one-factor-at-a-time reference.
    by_id = {r["id"]: r for r in rows}
    out = []

    def emit(parameter, case, value, key):
        r = by_id[key]
        out.append(
            dict(
                parameter=parameter,
                case=case,
                value=value,
                smoothed=int(r["gated"]),
                scale=r["scale"],
                nse=r["nse"],
                peak_error=r["peak_error"],
            )
        )

    for param, cases, levels in [
        ("kernel", ("g_standard", "s_standard"), {1: "kw1", 5: "", 10: "kw10", 20: "kw20"}),
        ("alpha", ("g_sharp", "s_sharp"), {0: "a0", 0.15: "a015", 0.25: "", 0.35: "a035"}),
        ("smoothing", ("g_flat", "s_flat"), {200: "smoothing200", 300: "", 400: "smoothing400"}),
        ("tv", ("g_flat", "g_standard"), {0: "tv0", 0.005: "", 0.05: "tv0p05"}),
        (
            "delta_pct",
            [f"{f}_{c}" for f in ("g", "s") for c in ("flat", "standard", "sharp", "extreme")],
            {0: "delta0", 5: "delta0.05", 10: "", 20: "delta0.2"},
        ),
    ]:
        for case in cases:
            base = "fr_" + case + "_s42"
            for value, suffix in levels.items():
                if not suffix:
                    key = base
                elif param in ("smoothing", "delta_pct"):
                    key = base + "_" + suffix
                else:
                    alias = case.replace("s_", "sq_").replace("standard", "std")
                    key = f"fr_u2a_{alias}_{suffix}_s42"
                emit(param, case, value, key)
    return out


def es_screen(folder, key, obs_hash, cfg, curves):
    manifest = read(folder / "es_screen.json")
    source = folder / "es_screen.npz"
    expected = es_variants(key)
    if (
        not expected
        or manifest["key"] != key
        or manifest["inputs_sha256"] != obs_hash
        or manifest["profiles_sha256"] != digest(source)
        or set(manifest["variants"]) != set(expected)
    ):
        raise ValueError("Mismatched ES-MDA sensitivity provenance for " + key)
    a, mu, sd = cfg["physics_bumps"][0]
    truth = audit.reference(mu, a, sd, cfg["anomaly_type"])
    rows = []
    with np.load(source) as data:
        if set(data.files) != set(expected):
            raise ValueError("Missing ES-MDA variants")
        for tag, overrides in expected.items():
            item = manifest["variants"][tag]
            settings = item["settings"]
            y = data[tag]
            if (
                item["overrides"] != overrides
                or y.shape != (500,)
                or not np.isfinite(y).all()
                or any(settings.get(k) != v for k, v in overrides.items())
                or settings["seed"] != 42
                or settings["da_n_ctrl"] != 400
                or settings["da_nx"] != 2000
            ):
                raise ValueError("Invalid sensitivity branch " + tag)
            ident = key.removesuffix("_c2") + "_" + tag
            curves[ident] = y
            rows.append(
                dict(
                    id=ident,
                    case=cfg["case"],
                    seed=42,
                    variant=tag,
                    corr=settings["da_prior_corr_sigma"],
                    members=settings.get("da_ensemble_size", 100),
                    updates=settings.get("da_n_alpha", 8),
                    prior_std=settings.get("da_prior_std", 0.015),
                    raw_nse=audit.nse(truth, y),
                    gated_nse=audit.nse(truth, audit.smooth_if_needed(y)),
                    observations_sha256=obs_hash,
                )
            )
    return rows


def paired_s10(root, out, tasks, spec, matrix, curves):
    """Use MPS consistently for seed 44 in S10 only, with the CUDA overlap retained."""
    ctl = root / ".campaign"
    receipt = read(ctl / "s10_import.json")
    if receipt != s10_block.receipt(root, tasks, spec):
        raise ValueError("Incomplete S10 import")
    table(out / "s10_reused_cuda_controls.csv", matrix)
    table(out / "table_s10_reused_cuda_controls.csv", summary(
        matrix, ["amplitude", "sigma_m"], ["first_max_m", "width_ratio"], lambda _: 3))
    controls = ctl / "s10_controls"
    paired = []
    for key in receipt["assignment"]["controls"]:
        cfg = spec["training"][key]
        run = controls / "training" / receipt["records"][key]["run"]
        orig = root / key / load_result(root, key)["run"]
        with np.load(run / "data/observations.npz") as a, np.load(orig / "data/observations.npz") as b:
            for channel in ("obs_h", "obs_u", "bc_h", "bc_u"):
                np.testing.assert_array_equal(a[channel], b[channel])
        raw = audit.profile(controls / key / "raw.npy")
        curves["s10_" + key + "_pre_gn"] = np.load(run / "data/n_pred_pre_gn.npy")
        curves["s10_" + key + "_gn"] = raw
        rows = []
        score(tasks[key], cfg, raw, raw, [], rows)
        new, = rows
        i, = [i for i, row in enumerate(matrix)
              if all(row[f] == new[f] for f in ("amplitude", "sigma_m", "seed"))]
        old = matrix[i]
        paired.append(dict(id=key, cuda_location=old["first_max_m"], mps_location=new["first_max_m"],
                           cuda_width=old["width_ratio"], mps_width=new["width_ratio"],
                           max_abs_n=np.max(abs(raw - curves[key + "_gn"]))))
        matrix[i] = new
    table(out / "s10_device_overlap.csv", paired)
    shutil.copy2(ctl / "s10_import.json", out / "s10_import.json")


def collect(root, out, tasks, spec, partial):
    external = s10_block.assigned(root / ".campaign", tasks, spec)
    if not partial and (root / ".campaign/s10_import.json").exists() != bool(external):
        raise ValueError("Incomplete S10 assignment or receipt")
    available = {p.parent.name for p in root.glob("*/result.json")}
    wanted = {k for k, t in tasks.items() if t["action"] in ("repeat", "post_only")}
    if not partial and wanted - available:
        raise ValueError(f"Missing {len(wanted - available)} jobs. Use --partial for diagnostics only.")
    main, matrix, rows, forward, times, weights = [], [], [], [], [], []
    devices = set()
    extra_es = []
    curves = {}
    for key, t in tasks.items():
        if t["action"] == "keep":
            fam, name, seed = key[5:].split("_")
            y = audit.profile(SRC / f"outs/nsga2_baseline_L1_{seed}/{fam}_{name}_n_pred.npy")
            score(t, spec["training"][f"fr_{fam[0]}_{name}_{seed}"], y, y, main, matrix)
            curves[key] = y
            continue
        if key not in wanted or key not in available:
            continue
        folder = root / key
        res = load_result(root, key)
        run = (folder / res["run"]).resolve()
        meta = verify(run)
        cfg = meta["config"]
        base = t["requires"] or key
        expected = {**spec["defaults"], **spec["training"][base]}
        if (
            any(cfg.get(k) != v for k, v in expected.items())
            or meta["truth_sha256"] != spec["truth_sha256"][tasks[base]["truth"]]
            or res["observations_sha256"] != meta["observations_sha256"]
            or cfg["name"] != "wrr_v2_" + base
        ):
            raise ValueError("Unexpected training provenance for " + key)
        if t["requires"] and res["parent_sha256"] != digest(root / base / "result.json"):
            raise ValueError("Changed parent " + base)
        if t["method"] == "Forward":
            info = read(folder / "fwd_metrics.json")
            if info["seed"] != cfg["seed"] or info["grid"] != {"Nx": 16000, "Nt": 721}:
                raise ValueError("Unexpected forward run " + key)
            # eval_forward_dense stores Q=Bhu. The state-network comparison uses q=hu.
            width = 15.0
            discharge_rmse = info["Q"]["full"]["rmse"]
            forward.append(
                dict(
                    state_layers=cfg["state_layers"],
                    input_mode="fourier" if cfg["fourier"] else "raw",
                    seed=cfg["seed"],
                    h_rmse_cm=100 * info["h"]["full"]["rmse"],
                    Q_rmse_m3_s=discharge_rmse,
                    width_m=width,
                    q_rmse_m2_s=discharge_rmse / width,
                    run=key,
                )
            )
            if key == "fwd_depth4_ffe_s42":
                for name in (
                    "fwd_metrics.json",
                    "fwd_dense_sub.npz",
                    "forward_windows.json",
                    "forward_windows.tex",
                ):
                    shutil.copyfile(folder / name, out / name)
            continue
        y = audit.profile(folder / "n_pred.npy")
        raw = audit.profile(folder / "raw.npy") if (folder / "raw.npy").exists() else y
        curves[key] = y
        if "post" in res:
            post = folder / res["post"]
            m = read(folder / "post_manifest.json")
            if read(post / "post_status.json")["status"] != "complete" or any(
                digest(post / file) != sha for file, sha in m["files"].items()
            ):
                raise ValueError("Postprocessing changed: " + key)
            curves[key + "_gn"] = raw
            curves[key + "_pre_gn"] = np.load(run / "data/n_pred_pre_gn.npy")
            if key == "fr_g_standard_s42" and m["active"]:
                if "gn_projection.npz" not in m["files"]:
                    raise ValueError("Missing fitted RBF coefficients before terminal scaling")
                shutil.copy2(post / "gn_projection.npz", out / (key + "_gn_projection.npz"))
        else:
            m = {}
        if t["post"] == "reuse_grid":
            m = read(root / base / "post_manifest.json")
            raw = audit.profile(root / base / "raw.npy")
        score(t, cfg, raw, y, main, matrix)
        a, mu, sd = cfg["physics_bumps"][0]
        truth = audit.reference(mu, a, sd, cfg["anomaly_type"])
        curves[key + "_reference"] = truth
        if t["method"] in ("ES-MDA", "4D-Var"):
            curves[key + "_smoothed"] = audit.smooth_if_needed(y)
        if es_variants(key):
            extra_es.extend(es_screen(folder, key, res["observations_sha256"], cfg, curves))
        vals = read(folder / "metrics.json")
        rows.append(
            dict(
                id=key,
                paper=t["paper"],
                method=t["method"],
                seed=cfg["seed"],
                mu=mu,
                amplitude=a,
                sigma_m=sd,
                alpha=m.get("alpha"),
                gn=m.get("active"),
                gated=m.get("gated"),
                scale=res.get("scale", m.get("s")),
                nse=vals["nse"],
                kge=vals["kge"],
                peak_error=vals["pk"],
                first_max_m=vals["dx_c_abs_m"],
                location_m=vals["loc"],
                raw_nse=audit.nse(truth, raw),
                gated_nse=audit.nse(truth, curves.get(key + "_smoothed", y)),
                gated_first_max_m=abs(X[np.argmax(curves.get(key + "_smoothed", y))] - mu),
                training=str(run),
                source=str(folder),
            )
        )
        if t["method"] != "FR-PINN" or t["requires"]:
            continue
        device = "mps" if key in external else "NVIDIA GeForce RTX 4070 Ti"
        if not partial and meta["device_name"] != device:
            raise ValueError("Unexpected device " + key)
        if timed(t):
            devices.add(timing_record(root, key)["gpu_uuid"])
            ts = meta["cycles_timing"]
            if (
                len(devices) != 1
                or meta["device_name"] != "NVIDIA GeForce RTX 4070 Ti"
                or [r["epoch"] for r in ts] != [8000, 16000, 24000]
                or not 0
                < ts[0]["since_start_s"]
                < ts[1]["since_start_s"]
                < ts[2]["since_start_s"]
                <= meta["through_training_s"]
            ):
                raise ValueError("Unexpected timing data for " + key)
            times.append(
                dict(
                    cell=key[3:].rsplit("_", 1)[0],
                    seed=cfg["seed"],
                    secs_train=meta["through_training_s"],
                    dir=run.name,
                    **{f"c{i + 1}_s": r["since_start_s"] for i, r in enumerate(ts)},
                )
            )
        if key == "fr_g_standard_s42":
            baseline(out, y)
            for name in [
                "inverse_loss_history.csv",
                *(f"n_pred_epoch_{ep}.npy" for ep in (8000, 16000, 24000)),
            ]:
                if not partial or (run / "data" / name).exists():
                    shutil.copy2(run / "data" / name, out / name)
        if t["paper"] == "Fig7_8c1" or key.startswith("fr_g_standard_s"):
            with np.load(run / "data/network_weights.npz") as z:
                weights.append(
                    dict(
                        mu=mu,
                        seed=cfg["seed"],
                        dir=run.name,
                        B=z["state_embedding.B"].tolist(),
                        W1_norm=np.linalg.norm(z["state_net.0.weight"].astype(float), axis=0).tolist(),
                    )
                )
        if t["paper"] == "Fig8ab" or key == "fr_g_standard_s42":
            shutil.copy2(run / "data/network_weights.npz", out / (key + "_weights.npz"))
    if external and not partial:
        paired_s10(root, out, tasks, spec, matrix, curves)
    table(out / "profile_metrics.csv", rows)
    table(out / "es_screen_s42.csv", extra_es)
    table(out / "per_seed.csv", forward)
    table(out / "u2d_cycle_times.tsv", times, "\t")
    np.savez(out / "profiles.npz", x_m=X, **curves)
    for file, records in [
        ("ffe_all", weights),
        ("ffe_u2e_weights", [r for r in weights if r["mu"] not in (6750, 7500, 8000)]),
    ]:
        (out / (file + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in records))
    if not partial:
        if len(extra_es) != 16:
            raise ValueError("Missing Figure S2 parameter variations")
        if (len(weights), len(records), len(times), len(forward)) != (90, 75, 32, 30):
            raise ValueError("Missing figure data")
        table(out / "fr_sensitivity_s42.csv", sensitivity(rows))
        publish(out, main, matrix)
        (out / "COMPLETE").write_text(
            "334 planned experiments, 16 additional ES-MDA sensitivity results, "
            "34 postprocessing branches, 24 archived NSGA-II profiles\n"
            + ("4 matched S10 device controls (MPS, no timings)\n" if external else "")
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tasks, spec = plan()
    collect(args.results.resolve(), args.output, tasks, spec, args.partial)
