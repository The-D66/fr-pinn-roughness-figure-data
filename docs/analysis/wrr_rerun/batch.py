"""WRR bundle scheduler. No training or assimilation unless --run is supplied."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import workflow as w

LANES = ("timed", "main", "extra", "da")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
HOST_LOCK = Path.home() / ".wrr-station-v2.lock"


def groups(tasks):
    with (w.HERE / "fig4_timing_ids.csv").open() as f:
        timed = {r["id"] for r in csv.DictReader(f)}
    expected = {k for k, t in tasks.items() if w.timed(t)}
    if timed != expected or len(timed) != 32:
        raise ValueError("Figure 4 timing set changed")
    children, da = defaultdict(list), defaultdict(list)
    for k, t in tasks.items():
        if t["action"] == "post_only":
            children[t["requires"]].append(k)
        elif t["method"] in ("4D-Var", "ES-MDA"):
            da[t["requires"]].append(k)
    out = []
    for k, t in tasks.items():
        if t["action"] != "repeat" or t["requires"]:
            continue
        lane = "timed" if k in timed else "main" if k in da else "extra"
        out.append(dict(lane=lane, base=k, ids=[k, *children[k]], operators=0))
        if k in da:
            ids = sorted(da[k], key=lambda a: (tasks[a]["method"], tasks[a]["phase"], a))
            nvar = sum(tasks[a]["method"] == "4D-Var" for a in ids)
            out.append(dict(lane="da", base=k, ids=ids, operators=1 + 2 * nvar))
    return sorted(out, key=lambda g: LANES.index(g["lane"]))


def select(group, tasks, pilot):
    return [k for k in group["ids"] if not pilot or tasks[k]["phase"] == "1"]


def export(path, items, tasks):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["lane", "host", "base", "paper", "seed", "pilot", "requires", "operators", "results", "ids"]
        )
        for g in items:
            base = g["base"]
            t = tasks[base]
            da = g["lane"] == "da"
            writer.writerow(
                [
                    g["lane"],
                    "local" if da else "compute",
                    base,
                    t["paper"],
                    t["seed"],
                    int(bool(select(g, tasks, True))),
                    base if da else "",
                    g["operators"],
                    len(g["ids"]),
                    " ".join(g["ids"]),
                ]
            )


@contextmanager
def lock(file, exclusive):
    with file.open("a") as handle:
        fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        yield


def device_users(reported, proc=Path("/proc")):
    """WSL can omit live CUDA clients from nvidia-smi. Also inspect open DXG devices."""
    active = set(reported)
    stopped = {}
    groups = {}
    for process in proc.glob("[0-9]*"):
        pid = process.name
        try:
            if pid not in active and not any(
                os.readlink(fd) == "/dev/dxg" for fd in (process / "fd").iterdir()
            ):
                continue
            active.add(pid)
            # Only accept a stopped main thread while its identity and CPU counters stay fixed.
            fields = (process / "task" / pid / "stat").read_text().rsplit(") ", 1)[1].split()
            groups[pid] = fields[2]
            if fields[0] in ("T", "t"):
                stopped[pid] = [fields[19], fields[11], fields[12]]
                active.remove(pid)
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            # A PID returned by the driver is still counted if its state is unknown.
            continue
    return sorted(active), stopped, groups


def snapshot():
    def query(arg):
        return subprocess.check_output(
            ["nvidia-smi", arg, "--format=csv,noheader,nounits"], timeout=10, text=True
        ).strip()

    gpu, uuid, free, util = query("--query-gpu=name,uuid,memory.free,utilization.gpu").split(", ")
    reported = query("--query-compute-apps=pid").splitlines()
    pids, stopped, groups = device_users(reported) if Path("/dev/dxg").exists() else (reported, {}, {})
    cores = len(os.sched_getaffinity(0))
    return dict(
        at=time.time(),
        gpu=gpu,
        gpu_uuid=uuid,
        free_mib=int(free),
        utilization=int(util),
        driver_pids=reported,
        stopped=stopped,
        groups=groups,
        processes=pids,
        cpu_load=os.getloadavg()[0] / cores,
        cores=cores,
    )


def check_idle(sample):
    if (
        sample["gpu"] != "NVIDIA GeForce RTX 4070 Ti"
        or sample["processes"]
        or sample["cpu_load"] > 0.5
        or sample.get("utilization", 0) > 15
    ):
        raise RuntimeError(f"Timed lane needs an idle server: {sample}")


def isolated(first, sample, pid):
    # PyClaw workers may inherit the training process's open DXG descriptor on fork.
    active = sample["processes"]
    return (
        sample["gpu_uuid"] == first["gpu_uuid"]
        and sample["cpu_load"] <= 0.8
        and sample["stopped"] == first["stopped"]
        and str(pid) in active
        and all(p == str(pid) or sample["groups"].get(p) == str(pid) for p in active)
    )


def available_gib():
    if sys.platform == "darwin":
        vm = subprocess.check_output(["vm_stat"], text=True)
        size = int(re.search(r"page size of (\d+)", vm)[1])
        pages = sum(map(int, re.findall(r"Pages (?:free|inactive):\s+(\d+)", vm)))
        return pages * size / 2**30
    return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 2**20


def capacity(lane, requested, ram, free_mib=None, peak_mib=None):
    # Admission estimates, not peak measurements. Retain 4 GiB for the host.
    cpu_only = lane == "da"
    slots = min(requested, int((ram - 4) // (3 if cpu_only else 10)))
    if not cpu_only:
        if peak_mib is None:
            slots = min(slots, 1 if free_mib >= 6144 else 0)
        else:
            slots = min(slots, int((free_mib - 2048) // (peak_mib * 1.25)))
    if slots < 1:
        raise RuntimeError(f"Insufficient headroom: {ram:.1f} GiB RAM and {free_mib} MiB GPU free")
    return slots


def ready(root, group):
    if group["lane"] != "da":
        return True
    p = root / group["base"] / "job_status.json"
    return p.is_file() and w.read(p)["status"] == "complete"


def transfer_paths(root, items, tasks, kind):
    """Only export complete DA groups or their verified training inputs."""
    for g in items:
        if g["lane"] != "da" or not ready(root, g):
            continue
        base = g["base"]
        parent = w.load_result(root, base)
        if kind == "parents":
            run = (root / base / parent["run"]).resolve()
            name = run.relative_to(root / "training")
            if len(name.parts) != 1:
                raise ValueError("Unexpected archive path")
            w.verify(run)
            if w.timed(tasks[base]):
                w.timing_record(root, base)
            yield base
            yield str(Path("training") / name)
        else:
            paths = [root / k / "job_status.json" for k in g["ids"]]
            if not all(p.exists() and w.read(p)["status"] == "complete" for p in paths):
                continue
            for k in g["ids"]:
                result = w.load_result(root, k)
                if (
                    result["parent_sha256"] != w.digest(root / base / "result.json")
                    or result["observations_sha256"] != parent["observations_sha256"]
                ):
                    raise ValueError("Changed parent for " + k)
            yield from g["ids"]


def run_unit(root, truth, ids, tasks, spec, workers):
    # Run once per process. Never import the training and SI patch drivers together.
    first = tasks[ids[0]]
    shared = {} if first["method"] in ("4D-Var", "ES-MDA") else None
    group = ("da_" if shared is not None else "") + (first["requires"] or ids[0])
    root.mkdir(exist_ok=True, parents=True)
    locks = root / ".locks"
    locks.mkdir(exist_ok=True)
    with lock(locks / group, True):
        for k in ids:
            w.execute(tasks[k], tasks, spec, root, truth, workers, shared=shared)


# Observed DA outputs are under 0.5 MiB per job. FR and dense jobs are much larger.
DA_RESERVE_GIB = 2


def check_disk(root, lane):
    reserve = DA_RESERVE_GIB if lane == "da" else 3
    if shutil.disk_usage(root).free < reserve * 2**30:
        raise RuntimeError(f"Less than {reserve} GiB disk space left")


def launch(group, ids, root, truth, workers):
    timed = group["lane"] == "timed"
    base = group["base"]
    check_disk(root, group["lane"])
    dest = root / ".batch"
    dest.mkdir(exist_ok=True)
    log = dest / f"{group['lane']}_{base}_{time.time_ns()}.log"
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--unit",
        *ids,
        "--results",
        str(root),
        "--truth-root",
        str(truth),
        "--workers",
        str(workers),
    ]
    env = dict(os.environ, MPLBACKEND="Agg", **{v: "1" for v in THREADS})
    if group["lane"] == "da":
        env["CUDA_VISIBLE_DEVICES"] = ""
    print("Starting", ids, log, flush=True)
    samples = []
    if group["lane"] != "da":
        samples.append(snapshot())
    if timed:
        check_idle(samples[0])
    with log.open("x") as stream:
        with subprocess.Popen(
            cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=timed
        ) as p:
            while True:
                try:
                    code = p.wait(timeout=(30 if timed else 10) if samples else None)
                    break
                except subprocess.TimeoutExpired:
                    samples.append(snapshot())
                    with log.with_suffix(".jsonl").open("a") as samples_log:
                        print(json.dumps(samples[-1]), file=samples_log)
    if code:
        raise RuntimeError(f"Worker failed, check {log}")
    if samples:
        print(
            "Sampled GPU usage increase (MiB, device-wide)",
            samples[0]["free_mib"] - min(s["free_mib"] for s in samples),
            flush=True,
        )
    if timed:
        # Keep operator load evidence outside the immutable result. A retry cannot silently
        # re-label an earlier, unmonitored training as a new timing measurement.
        result = w.load_result(root, base)
        run = root / base / result["run"]
        started = (run / "prepare_status.json").stat().st_mtime
        done = (run / "data/cycle_times.json").stat().st_mtime
        measured = [s for s in samples if started <= s["at"] <= done]
        valid = (
            samples[0]["at"] <= started
            and bool(measured)
            and all(isolated(samples[0], s, p.pid) for s in measured)
        )
        audit = dict(
            id=base,
            worker_pid=p.pid,
            valid=valid,
            result_sha256=w.digest(root / base / "result.json"),
            gpu_uuid=samples[0]["gpu_uuid"],
            samples=samples,
        )
        w.write_json(root / base / "timing_audit.json", audit)
        if not valid:
            raise RuntimeError(f"Review timing interference for {base}")
    print("Finished", ids, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--paths", choices=("parents", "da"), help="List verified directories for tar")
    parser.add_argument("--run", choices=LANES)
    parser.add_argument("--check-server", action="store_true")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--truth-root", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--peak-mib", type=int, help="Measured per-job GPU memory for untimed training")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--unit", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    tasks, spec = w.plan()
    items = groups(tasks)
    if args.csv:
        export(args.csv, items, tasks)
    if args.paths:
        if not args.results or args.run or args.unit:
            parser.error("Supply only --paths and --results for transfers")
        with lock(HOST_LOCK, False):
            for path in list(transfer_paths(args.results.resolve(), items, tasks, args.paths)):
                print(path)
        return
    if args.check_server:
        sample = snapshot()
        print(sample)
        check_idle(sample)
    if not args.run and not args.unit:
        print("Plan only", dict(Counter(g["lane"] for g in items)))
        return
    if not args.results or not args.truth_root:
        parser.error("Supply --results and --truth-root")
    root, truth = args.results.resolve(), args.truth_root.resolve(strict=True)
    if args.unit:
        run_unit(root, truth, args.unit, tasks, spec, args.workers)
        return
    maximum = {"timed": 1, "main": 2, "extra": 2, "da": 8}[args.run]
    if not 1 <= args.jobs <= maximum or (args.limit is not None and args.limit < 1):
        parser.error(f"{args.run} allows 1 to {maximum} workers and positive limits")
    if args.run == "timed" and args.workers != 10:
        parser.error("Keep the historical kernel worker count")
    if args.peak_mib is not None and (args.run not in ("main", "extra") or args.peak_mib <= 0):
        parser.error("Use a positive peak estimate for main/extra only")
    chosen = [
        (g, select(g, tasks, args.pilot)) for g in items if g["lane"] == args.run and ready(root, g)
    ]
    chosen = [(g, ids) for g, ids in chosen if ids]
    if not chosen:
        print("No ready bundles. Check completed parents and pilot selection.")
        return
    root.mkdir(parents=True, exist_ok=True)
    with lock(HOST_LOCK, args.run == "timed"):
        todo = []
        for g, ids in chosen:
            if all(
                (root / k / "result.json").is_file()
                and w.read(root / k / "job_status.json")["status"] == "complete"
                for k in ids
            ):
                for k in ids:
                    w.load_result(root, k)
                if args.run == "timed":
                    w.timing_record(root, g["base"])
            else:
                todo.append((g, ids))
        todo = todo[: args.limit]
        print("Pending ready bundles", len(todo), flush=True)
        if args.run == "da":
            todo.sort(key=lambda pair: -pair[0]["operators"])
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            while todo:
                free = None if args.run == "da" else snapshot()["free_mib"]
                n = capacity(args.run, args.jobs, available_gib(), free, args.peak_mib)
                futures = [pool.submit(launch, g, ids, root, truth, args.workers) for g, ids in todo[:n]]
                del todo[:n]
                for future in futures:
                    future.result()


if __name__ == "__main__":
    main()
