"""Optional paired S10 seed block on MPS. Never change the CUDA benchmark or timing set."""

import argparse
from itertools import product
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import batch
import workflow as w


def partition(tasks, spec):
    extra = sorted(k for k, t in tasks.items() if t["paper"] == "S10" and t["seed"] == "44")
    controls = ["fr_g_" + name + "_s44" for name in ("extreme", "flat", "sharp", "standard")]
    grid = set(product((.02, .05, .08, .12), (4200.,), (20., 100., 300., 1000.)))
    if len(extra) != 12 or not set(controls).issubset(tasks):
        raise ValueError("Incomplete S10 block")
    for key in extra + controls:
        t = tasks[key]
        cfg = spec["training"][key]
        point, = cfg["physics_bumps"]
        if (t["method"] != "FR-PINN" or t["action"] != "repeat" or t["requires"]
                or cfg["anomaly_type"] != "gaussian" or cfg["seed"] != 44
                or cfg["noise_seed"] != 44 or tuple(point) not in grid
                or w.timed(t) != (key in controls)):
            raise ValueError("Unexpected S10 cell " + key)
        grid.remove(tuple(point))
    return extra, controls


def assignment(tasks, spec):
    extra, controls = partition(tasks, spec)
    return dict(device="mps", seed=44, external=extra, controls=controls,
                plan=w.digest(w.HERE / "plan.csv"), config=w.digest(w.HERE / "config.json"))


def assigned(control, tasks, spec):
    file = control / "s10_assignment.json"
    if not file.exists():
        return set()
    a = assignment(tasks, spec)
    if w.read(file) != a:
        raise ValueError("S10 assignment mismatch")
    return set(a["external"])


def folder(root, key, a):
    return root / ".campaign/s10_controls" if key in a["controls"] else root


def evidence(root, key, tasks, spec, truth=None):
    res = w.load_result(root, key)
    run = (root / key / res["run"]).resolve()
    if truth is not None:
        w.parent(root, key, w.config(tasks, spec, key, truth))
    m = w.verify(run)
    p = root / key / res["post"]
    post = w.read(p / "post_manifest.json")
    if (run.parent != root / "training" or m["device_name"] != "mps"
            or m["noise_protocol"] != "station-v2" or m["truth_sha256"] != spec["truth_sha256"][tasks[key]["truth"]]
            or res["observations_sha256"] != m["observations_sha256"]
            or w.read(root / key / "post_manifest.json") != post
            or w.read(p / "post_status.json")["status"] != "complete"
            or post["training_sha256"] != w.digest(run / "artifacts.json")
            or post["files"]["n_pred_gn.npy"] != w.digest(root / key / "raw.npy")
            or any(w.digest(p / name) != h for name, h in post["files"].items())):
        raise ValueError("Invalid MPS provenance " + key)
    return dict(result=w.digest(root / key / "result.json"), run=run.name,
                observations=m["observations_sha256"], model=m["checkpoint_sha256"],
                pre_gn=m["profile_sha256"], raw=post["files"]["n_pred_gn.npy"])


def receipt(root, tasks, spec, truth=None):
    a = assignment(tasks, spec)
    return dict(assignment=a, records={
        k: evidence(folder(root, k, a), k, tasks, spec, truth)
        for k in a["external"] + a["controls"]
    })


def run_block(root, truth, tasks, spec):
    control = root / ".campaign"
    logs = control / "s10_logs"
    logs.mkdir(exist_ok=True, parents=True)
    a = assignment(tasks, spec)
    job = control / "s10_assignment.json"
    if job.exists():
        assigned(control, tasks, spec)
    elif any((root / k).exists() for k in a["controls"] + a["external"]):
        raise ValueError("Use a separate MPS result directory")
    else:
        w.write_json(job, a)
    env = dict(os.environ, **{k: "1" for k in batch.THREADS}, MPLBACKEND="Agg",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    for key in a["external"] + a["controls"]:
        base = folder(root, key, a)
        if not (base / key / "result.json").exists():
            if shutil.disk_usage(root).free < 3 * 2**30:
                raise RuntimeError("Less than 3 GiB available on MPS host")
            cmd = [sys.executable, "-uB", str(w.HERE / "batch.py"), "--results", str(base),
                   "--truth-root", str(truth), "--workers", "10", "--unit", key]
            print(time.strftime("%F %T"), "start", key, flush=True)
            with (logs / (key + ".log")).open("ab") as stream:
                subprocess.run(cmd, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT)
        row = evidence(base, key, tasks, spec, truth)
        print(time.strftime("%F %T"), "verified", key, row["pre_gn"], flush=True)
    w.write_json(control / "s10_manifest.json", receipt(root, tasks, spec))
    print(time.strftime("%F %T"), "complete", flush=True)


def reserve(root, tasks, spec):
    control = root / ".campaign"
    a = assignment(tasks, spec)
    with batch.lock(control / "server.lock", True):
        if not (control / "hold").exists() or (control / "s10_assignment.json").exists():
            raise ValueError("Require held, stopped and unassigned server")
        if any((root / k).exists() for k in a["external"]):
            raise ValueError("S10 cell already started")
        for k in a["controls"]:
            w.timing_record(root, k)
        w.write_json(control / "s10_assignment.json", a)


def install(root, source, truth, tasks, spec):
    ctl = root / ".campaign"
    a = assignment(tasks, spec)
    if not assigned(ctl, tasks, spec) or not assigned(source / ".campaign", tasks, spec):
        raise ValueError("Unreserved block")
    rec = w.read(source / ".campaign/s10_manifest.json")
    if rec != receipt(source, tasks, spec, truth):
        raise ValueError("Transfer mismatch")
    paths = [Path(".campaign/s10_" + name) for name in ("controls", "logs")]
    for key in a["external"]:
        paths.extend([Path("training") / rec["records"][key]["run"], Path(key)])
    for path in paths:
        if (root / path).exists() or (root / path).is_symlink() or not (source / path).is_dir():
            raise FileExistsError(path)
    for path in paths:
        (source / path).rename(root / path)
    if rec != receipt(root, tasks, spec):
        raise ValueError("Installed block does not match manifest")
    w.write_json(ctl / "s10_import.json", rec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--truth-root", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", action="store_true")
    group.add_argument("--reserve", action="store_true")
    group.add_argument("--install", type=Path)
    args = parser.parse_args()
    root = args.results.resolve()
    tasks, spec = w.plan()
    if args.reserve:
        reserve(root, tasks, spec)
    else:
        if not args.truth_root:
            parser.error("Supply --truth-root")
        truth = args.truth_root.resolve(strict=True)
        ctl = root / ".campaign"
        ctl.mkdir(parents=True, exist_ok=True)
        with batch.lock(ctl / "s10.lock", True):
            if args.run:
                run_block(root, truth, tasks, spec)
            else:
                install(root, args.install.resolve(strict=True), truth, tasks, spec)
