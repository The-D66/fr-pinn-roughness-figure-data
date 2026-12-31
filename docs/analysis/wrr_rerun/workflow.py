"""One explicit WRR job per invocation. With no --run this just validates the plan."""

from collections import Counter
from pathlib import Path
import argparse
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "src"
PATCH = HERE.parent / "noise_sweep/u2/si/patch"
DENSE = HERE.parent / "wrr_figs/forward_exp/eval_forward_dense.py"
sys.path.insert(0, str(SRC))
from wrr_archive import digest, stage, verify, write_json, profile_metrics
from obs_noise import PROTOCOL


def read(p):
    return json.loads(p.read_text())


def timed(t):
    return (
        t["method"] == "FR-PINN"
        and t["action"] == "repeat"
        and t["paper"] == "Fig6_S9"
        and t["seed"] in ("43", "44", "48", "49")
    )


def timing_record(root, key):
    audit = read(root / key / "timing_audit.json")
    if (
        audit["id"] != key
        or not audit["valid"]
        or audit["result_sha256"] != digest(root / key / "result.json")
    ):
        raise ValueError("Unverified timing: " + key)
    return audit


def plan():
    with (HERE / "plan.csv").open() as f:
        rows = list(csv.DictReader(f))
    tasks = {r["id"]: r for r in rows}
    spec = read(HERE / "config.json")
    check = Counter(t["method"] for t in rows if t["action"] == "repeat")
    if (
        len(tasks) != len(rows)
        or check != {"FR-PINN": 174, "Forward": 30, "4D-Var": 50, "ES-MDA": 80}
        or len(spec["training"]) != 204
        or len(spec["truth_sha256"]) != 37
    ):
        raise ValueError("Plan incomplete or job collision")
    for k, t in tasks.items():
        if t["action"] in ("keep", "optional"):
            continue
        base = t["requires"] or k
        c = spec["training"][base]
        if (
            c["seed"] != int(t["seed"])
            or c["noise_seed"] != c["seed"]
            or tasks[base]["truth"] not in spec["truth_sha256"]
        ):
            raise ValueError(k)
        if t["method"] in ("4D-Var", "ES-MDA"):
            if base != "fr_" + k.split("_", 1)[1].split("_lam")[0].removesuffix("_c2"):
                raise ValueError("Mismatched observations for " + k)
    return tasks, spec


def config(tasks, spec, key, truth_root):
    file = tasks[key]["truth"]
    truth = truth_root / file
    if digest(truth) != spec["truth_sha256"][file]:
        raise ValueError("Truth changed: " + file)
    return dict(
        **spec["defaults"],
        **spec["training"][key],
        name="wrr_v2_" + key,
        data_path=str(truth),
        noise_protocol=PROTOCOL,
        step_b_ds2_sigma=0.060,
    )


def load_result(root, key):
    folder = root / key
    res = read(folder / "result.json")
    if (
        res["id"] != key
        or read(folder / "job_status.json")["status"] != "complete"
        or res["protocol"] != PROTOCOL
        or res["config_sha256"] != digest(HERE / "config.json")
        or res["plan_sha256"] != digest(HERE / "plan.csv")
    ):
        raise ValueError("Stale or incomplete " + key)
    for name, h in res["files"].items():
        if digest(folder / name) != h:
            raise ValueError("Changed " + name)
    return res


DA_ARTIFACTS = (
    "data/anchor.npz",
    "data/observations.npz",
    "data/run_manifest.json",
    "data/n_pred_pre_gn.npy",
    "data/metrics_pre_gn.json",
    "data/network_weights.npz",
    "checkpoints/model_best_pre_gn.pth",
)


def verify_da_parent(root, key, run):
    """Only DA may consume a partial mirror of an audited FR archive."""
    marker = run / ".da_input.json"
    if not marker.exists():
        return verify(run)
    record = read(marker)
    job = root / key
    result = load_result(root, key)
    if (
        record["base"] != key
        or record["result"] != digest(job / "result.json")
        or "post_manifest.json" not in result["files"]
        or run.resolve() != root.resolve() / record["run"]
        or (job / result["run"]).resolve() != run.resolve()
        or read(run / "train_status.json")["status"] != "complete"
    ):
        raise ValueError("Unverified DA parent " + key)
    post = read(job / "post_manifest.json")
    if digest(run / "artifacts.json") != post["training_sha256"]:
        raise ValueError("Changed training index " + key)
    files = read(run / "artifacts.json")
    for name in DA_ARTIFACTS:
        if files.get(name) != digest(run / name):
            raise ValueError("Changed DA input " + name)
    if (
        files["data/anchor.npz"] != post["anchor_sha256"]
        or files["checkpoints/model_best_pre_gn.pth"] != record["model"]
        or files["data/n_pred_pre_gn.npy"] != record["profile"]
        or not (files["data/observations.npz"] == post["observations_sha256"]
                == result["observations_sha256"] == record["observations"])
    ):
        raise ValueError("DA mirror differs from server " + key)
    return read(run / "data/run_manifest.json")


def parent(root, key, cfg, *, da=False):
    res = load_result(root, key)
    run = root / key / res["run"]
    meta = verify_da_parent(root, key, run) if da else verify(run)
    # A copied archive retains the original absolute path. Only the directory may differ.
    recorded = meta["config"]
    if (
        Path(recorded["data_path"]).name != Path(cfg["data_path"]).name
        or dict(recorded, data_path=cfg["data_path"]) != cfg
        or meta["truth_sha256"] != digest(cfg["data_path"])
        or meta["observations_sha256"] != res["observations_sha256"]
        or digest(run / "data/observations.npz") != res["observations_sha256"]
    ):
        raise ValueError("Training config or truth mismatch: " + key)
    return run


def da_config(t, cfg, z):
    kind, value = t["options"].split("=")
    settings = dict(
        data_path=cfg["data_path"],
        n_sensors=11,
        layout=list(range(0, 10001, 1000)),
        obs_mode="h+u",
        da_nx=2000,
        da_n_ctrl=400,
        noise_sigma_h=0.003,
        noise_sigma_u=0.01,
        noise_seed=cfg["noise_seed"],
        seed=cfg["seed"],
        da_sigma_h=0.003,
        da_sigma_u=0.01,
        da_bc_mode="boundary_station",
        da_inputs_npz=str(z),
        da_boundary_obs=True,
    )
    if kind == "lambda":
        settings.update(
            da_time_points=None,
            da_forward_output_times=1080,
            da_tv_lambda=float(value),
            da_bg_lambda=1000.0,
            da_maxiter=300,
            da_outer=3,
            da_fd_step=0.002,
        )
    elif kind == "corr":
        settings["da_prior_corr_sigma"] = float(value)
    else:
        raise ValueError(kind)
    return settings


def da_inputs(settings):
    # Use the actual archived same-input solver. Never import the training driver in this process.
    sys.path.insert(0, str(PATCH))
    import experiments as solver
    import pyclaw_solver

    for module in (solver, pyclaw_solver):
        if Path(module.__file__).resolve().parent != PATCH:
            raise RuntimeError("Launch DA in a fresh process")
    shared = solver._si_inputs(settings, settings["layout"])
    with np.load(settings["da_inputs_npz"]) as z:
        meta = json.loads(str(z["meta"]))
        if meta["seed"] != settings["seed"] or meta["noise_protocol"] != PROTOCOL:
            raise ValueError("Mismatched observations")
        for v in ("h", "u"):
            both = z["bc_" + v]
            y = np.column_stack((both[:, 0], z["obs_" + v].T, both[:, 1]))
            np.testing.assert_array_equal(shared[v + "_obs"], y)
        np.testing.assert_array_equal(shared["times"], z["obs_t"])
    return solver


def solve_da(t, settings, solver, inputs_sha, shared):
    """Share only the unperturbed background linearization within one DA group."""
    var = t["method"] == "4D-Var"
    signature = (
        t["requires"],
        inputs_sha,
        settings["data_path"],
        settings["seed"],
        settings["da_nx"],
        settings["da_n_ctrl"],
        settings.get("da_fd_step", 0.002),
        settings["obs_mode"],
        tuple(settings["layout"]),
        settings["da_boundary_obs"],
        settings["da_bc_mode"],
    )
    source = t["id"]
    if shared:
        if signature != shared["signature"]:
            raise ValueError("Cannot share DA background across inputs or operators")
        # ES-MDA explicitly discards the last 4D-Var iterate. Its cache key differs.
        settings["_da_linear_model_cache" if var else "_da_base_model_cache"] = shared["base"]
        source = shared["source"]
    fun = solver.run_4dvar_inversion if var else solver.run_esmda_inversion
    y = np.asarray(fun(settings), float).ravel()
    if shared is not None and not shared:
        base = settings["_da_base_model_cache" if var else "_da_linear_model_cache"]
        if not np.all(base["base_ctrl"] == solver.proj_config.MANNING_BASE):
            raise ValueError("Expected initial DA background")
        for array in base.values():
            if isinstance(array, np.ndarray):
                array.setflags(write=False)
        shared.update(signature=signature, base=base, source=source)
    return y, source


def es_variants(key):
    """Additional points in Fig. S2e–h. The c2 and c50 profiles already have separate IDs."""
    if key not in ("es_g_standard_s42_c2", "es_g_sharp_s42_c2"):
        return {}
    options = {f"c{c}": dict(da_prior_corr_sigma=float(c)) for c in (6, 8, 10, 20, 25)}
    if key == "es_g_standard_s42_c2":
        options.update(
            ne200=dict(da_ensemble_size=200),
            ne400=dict(da_ensemble_size=400),
            a2=dict(da_n_alpha=2),
            a4=dict(da_n_alpha=4),
            p08=dict(da_prior_std=0.008),
            p30=dict(da_prior_std=0.030),
        )
    return options


def run_es_screen(t, cfg, inp, solver, inputs_sha, shared):
    if not shared:
        raise ValueError("S2 sensitivity requires a verified background")
    profiles = {}
    records = {}
    for name, override in es_variants(t["id"]).items():
        settings = da_config(t, cfg, inp)
        settings.update(override)
        saved = dict(settings)
        t0 = time.monotonic()
        if da_inputs(settings) is not solver:
            raise RuntimeError("Changed SI solver")
        y, source = solve_da(t, settings, solver, inputs_sha, shared)
        if y.shape != (500,) or not np.isfinite(y).all():
            raise ValueError("Invalid raw ES-MDA sensitivity profile")
        profiles[name] = y
        records[name] = dict(
            seconds=time.monotonic() - t0, background_from=source, settings=saved, overrides=override
        )
        print("Fig. S2", t["id"], name, source, flush=True)
    out = inp.parent / "es_screen.npz"
    np.savez(out, **profiles)
    write_json(
        out.with_suffix(".json"),
        dict(key=t["id"], inputs_sha256=inputs_sha, profiles_sha256=digest(out), variants=records),
    )


def assimilate(t, cfg, run, folder, shared=None):
    inp = folder / "observations.npz"
    shutil.copyfile(run / "data/observations.npz", inp)
    settings = da_config(t, cfg, inp)
    write_json(folder / "settings.json", settings)
    for p in (
        PATCH / "experiments.py",
        PATCH / "pyclaw_solver.py",
        SRC / "config.py",
        SRC / "obs_noise.py",
    ):
        shutil.copyfile(p, folder / p.name)
    solver = da_inputs(settings)
    # Avoid logging every PyClaw frame for each of the 400 finite differences.
    logging.getLogger("pyclaw.controller").setLevel(logging.WARNING)
    inputs_sha = digest(inp)
    if es_variants(t["id"]) and shared is None:
        shared = {}
    start = time.monotonic()
    y, source = solve_da(t, settings, solver, inputs_sha, shared)
    if y.shape != (500,) or not np.isfinite(y).all():
        raise ValueError("Invalid DA profile")
    write_json(
        folder / "assimilation.json",
        dict(
            seconds=time.monotonic() - start,
            obs_cost=settings.get("_last_obs_cost"),
            inputs_sha256=inputs_sha,
            background_from=source,
            background_reused=source != t["id"],
        ),
    )
    if es_variants(t["id"]):
        run_es_screen(t, cfg, inp, solver, inputs_sha, shared)
    return y


def dense(run, folder, cfg):
    shutil.copy2(DENSE, folder / DENSE.name)
    fig3 = cfg["state_layers"] == 4 and cfg["fourier"] and cfg["seed"] == 42
    dest = folder / "data" if fig3 else folder
    dest.mkdir(exist_ok=True)
    cmd = [
        sys.executable,
        "-B",
        str(folder / DENSE.name),
        str(run),
        "--data",
        cfg["data_path"],
        "--output-dir",
        str(dest),
    ]
    if not fig3:
        cmd.append("--no-full")
    with subprocess.Popen(
        cmd,
        env=dict(os.environ, EVAL_SRC_DIR=str(SRC)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        for line in proc.stdout:
            print(line, end="")
        if proc.wait():
            raise RuntimeError("Dense evaluation failed")
    if fig3:
        for name in ("fwd_dense_sub.npz", "fwd_metrics.json"):
            (dest / name).rename(folder / name)
        script = DENSE.with_name("recompute_table3.py")
        shutil.copy2(script, folder / script.name)
        print(
            subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(folder / script.name),
                    str(folder),
                    "--out",
                    str(folder / "forward_windows.json"),
                ],
                text=True,
            )
        )
    if read(folder / "fwd_metrics.json")["grid"] != {"Nt": 721, "Nx": 16000}:
        raise ValueError("Unexpected forward grid")


def rescale(post, delta):
    m = read(post / "post_manifest.json")
    if (
        not m["fit"]
        or len(m["grid"]) != 15
        or m["files"]["profiles.csv"] != digest(post / "profiles.csv")
    ):
        raise ValueError("Incomplete fit grid")
    minimum = min(c for _, c in m["grid"])
    scale = next(s for s, c in m["grid"] if c <= minimum * (1 if m["gated"] else 1 + delta))
    base = np.genfromtxt(post / "profiles.csv", names=True, delimiter=",")["base"]
    return np.clip(0.03 + scale * (base - 0.03), 0.0301, 0.2499), scale


def execute(t, tasks, spec, root, truth_root, workers, *, shared=None):
    key = t["id"]
    if t["action"] not in ("repeat", "post_only"):
        raise ValueError("Not in the official run list: " + key)
    folder = root / key
    # Results are never overwritten. A failed job can be retried with a new attempt.
    if (folder / "result.json").exists() and read(folder / "job_status.json")["status"] == "complete":
        load_result(root, key)
        print("Already complete:", key)
        return
    if folder.exists():
        status = folder / "job_status.json"
        if not status.is_file() or read(status)["status"] != "failed":
            raise ValueError("Check active or interrupted attempt: " + str(folder))
        folder.rename(root / (key + ".failed." + str(time.time_ns())))
    folder.mkdir(parents=True)
    with stage(folder, "job"):
        before = Path.cwd()
        try:
            os.chdir(folder)
            base = t["requires"] or key
            cfg = config(tasks, spec, base, truth_root)
            write_json(folder / "task.json", dict(task=t, config=cfg))
            shutil.copy2(__file__, folder / "workflow.py")
            result = dict(
                id=key,
                protocol=PROTOCOL,
                config_sha256=digest(HERE / "config.json"),
                plan_sha256=digest(HERE / "plan.csv"),
            )
            if t["requires"]:
                run = parent(root, base, cfg, da=t["method"] in ("4D-Var", "ES-MDA"))
                result["parent_sha256"] = digest(root / base / "result.json")
            else:
                from run_noise_sweep import train_config

                run = train_config(cfg, root / "training")
                verify(run)
            result["run"] = os.path.relpath(run, folder)
            result["observations_sha256"] = digest(run / "data/observations.npz")
            if t["post"] == "dense":
                dense(run, folder, cfg)
            else:
                if t["method"] in ("ES-MDA", "4D-Var"):
                    y = assimilate(t, cfg, run, folder, shared)
                elif t["post"] == "reuse_grid":
                    post = root / base / load_result(root, base)["post"]
                    y, result["scale"] = rescale(post, float(t["options"].split("=")[1]))
                else:
                    from wrr_gn import process

                    opts = {}
                    if "=" in t["options"]:
                        k, v = t["options"].split("=")
                        opts[k] = float(v)
                    post = process(run, workers=workers, fit=t["post"] == "gn+fit", **opts)
                    result["post"] = os.path.relpath(post, folder)
                    shutil.copy2(post / "post_manifest.json", folder / "post_manifest.json")
                    shutil.copy2(post / "n_pred_gn.npy", folder / "raw.npy")
                    y = np.load(post / "n_pred.npy")
                with np.load(run / "data/anchor.npz") as anchor:
                    metrics = profile_metrics(y, anchor, cfg)
                write_json(folder / "metrics.json", metrics)
                np.save(folder / "n_pred.npy", y)
            result["files"] = {
                str(p.relative_to(folder)): digest(p)
                for p in folder.rglob("*")
                if p.is_file()
                and p.suffix in (".npy", ".npz", ".json", ".py")
                and p.name != "job_status.json"
            }
            write_json(folder / "result.json", result)
        finally:
            os.chdir(before)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", metavar="ID")
    ap.add_argument("--results", type=Path)
    ap.add_argument("--truth-root", type=Path)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    tasks, spec = plan()
    if args.run is None:
        print("Plan only", dict(sorted(Counter(t["phase"] for t in tasks.values()).items())))
        if args.truth_root:
            for name, sha in spec["truth_sha256"].items():
                if digest(args.truth_root / name) != sha:
                    raise ValueError(name)
            print("Verified all truth files")
        return
    if not args.results or not args.truth_root or args.run not in tasks:
        ap.error("Provide one plan ID, --results and --truth-root")
    import batch

    t = tasks[args.run]
    if timed(t):
        ap.error("Use batch.py --run timed for audited serial timings")
    with batch.lock(batch.HOST_LOCK, False):
        batch.run_unit(
            args.results.resolve(), args.truth_root.absolute(), [args.run], tasks, spec, args.workers
        )


if __name__ == "__main__":
    main()
