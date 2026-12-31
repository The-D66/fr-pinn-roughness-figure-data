"""Inspect or rerun a single FR-PINN, fixed-state, assimilation or NSGA-II experiment."""
from pathlib import Path
import argparse
import tempfile
import shutil
import numpy as np
import json
import os
import sys
import csv
import subprocess
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
WRR = ROOT/"docs/analysis/wrr_rerun"
sys.path[:0] = [str(WRR),str(ROOT/"src")]
for threadvar in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[threadvar]="1"
os.environ["MPLBACKEND"]="Agg"


def run(args):
    from workflow import plan, execute, digest
    jobs,spec=plan()
    searches=json.loads((ROOT/"nsga/inputs.json").read_text())
    key=args.id
    out=args.out.resolve()
    if key.startswith(("high_","n20_","n50_")):
        import noise_pair
        level,low=key.split("_",1)
        seeds=noise_pair.SEEDS if level=="high" else noise_pair.SWEEP_SEEDS
        if low not in {f"{case}_s{s}" for case in noise_pair.CASES for s in seeds}:
            raise ValueError("Choose an ID from the noise experiment in experiments.csv")
        filename="truth.npy" if low.startswith("null_") else jobs[low]["truth"]
        print("Higher noise",low,noise_pair.NOISE_LEVELS[level],"Reference",filename)
        if args.run:
            noise_pair.run(SimpleNamespace(id=low,release=ROOT,level=level,out=out/level,
                           truth=args.truth/filename,allow_regenerated=args.allow_regenerated,
                           workers=args.workers,cuda=False))
        return
    if key in searches:
        print("NSGA-II, 100 generations of 100 candidates.", searches[key]["case"], searches[key]["seed"])
        if args.run:
            out.mkdir(exist_ok=True,parents=True)
            queue=out/(key+".txt")
            queue.write_text(key+"\n")
            subprocess.run([sys.executable,"-B",str(ROOT/"nsga/nsga_paired.py"),
                            str(queue),str(out/"search"),"--workers",str(args.workers)],check=True,cwd=out)
        return
    control=key.startswith("null_s")
    main="fr_g_standard_s"+key[6:] if control else key
    if main not in jobs or jobs[main]["action"] not in ("repeat","post_only"):
        raise ValueError("Use an ID from experiments.csv")
    base=jobs[main]["requires"] or main
    filename="truth.npy" if control else jobs[base]["truth"]
    seq=list(dict.fromkeys([base,main])) if not control else [key]
    is_da=jobs[main]["method"] in ("4D-Var","ES-MDA")
    if is_da:
        seq=[key]
        print("Reading paired gauges for",base)
    print("Run order",seq,"Reference",filename)
    if not args.run:
        return
    truth=args.truth.resolve()
    ref=truth/filename
    if not ref.exists():
        raise FileNotFoundError("First use scripts/generate_truth.py for "+key)
    info=json.loads(ref.with_suffix(".json").read_text())
    sha=digest(ref)
    with (ROOT/"truth_index.csv").open() as stream:
        origin=next(r["original_sha256"] for r in csv.DictReader(stream) if r["truth"]==filename)
    if info["filename"]!=filename or info["original_sha256"]!=origin:
        raise ValueError("Reference index mismatch")
    if info["actual_sha256"]!=sha or max(info["max_abs_diff"].values())>1e-6:
        raise ValueError("Unexpected local reference. Recheck the simulation.")
    if sha!=info["original_sha256"]:
        if not args.allow_regenerated:
            raise ValueError("Different file encoding or numerical environment. Inspect the gauge comparison first.")
        print("Using a regenerated field with a different digest",sha)
        spec["truth_sha256"][filename]=sha
    out.mkdir(exist_ok=True,parents=True)
    if control:
        import null_control
        assert int(key[6:]) in (42,43,44,48,49)
        null_control.main(SimpleNamespace(release=ROOT,paired=out,truth=ref,verified_digest=sha,
                          out=out/"uniform",seed=int(key[6:])))
        return
    if is_da:
        # Using the paired gauges avoids retraining a separate network for each DA setting.
        from workflow import config, assimilate, write_json
        job=jobs[main]
        cfg=config(jobs,spec,base,truth)
        obs=ROOT/"observations"/(base+".npz")
        folder=out/main
        folder.mkdir(exist_ok=False)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            run=Path(tmp)
            (run/"data").mkdir()
            shutil.copyfile(obs,run/"data/observations.npz")
            os.chdir(folder)
            y=assimilate(job,cfg,run,folder)
            np.save(folder/"n_pred.npy",y)
            write_json(folder/"result.json",dict(id=key,observations_sha256=digest(obs),
                       n_pred_sha256=digest(folder/"n_pred.npy")))
            print("Raw estimate", folder/"n_pred.npy")
        return
    for task in seq:
        execute(jobs[task],jobs,spec,out,truth,args.workers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("--out",type=Path,default=Path("runs"))
    p.add_argument("--truth",type=Path,default=Path("truth"))
    p.add_argument("--run",action="store_true",help="Execute. Default: report required inputs only.")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--allow-regenerated",action="store_true",help="Use an independently verified local encoding of the reference field")
    a=p.parse_args()
    if a.workers<1:p.error("workers must be positive")
    run(a)
