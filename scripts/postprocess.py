"""Run the same GN and observation fit on a distributed selected profile."""
from pathlib import Path
import json
import argparse
import sys
import shutil
import hashlib
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def replay(key, out, workers, skip):
    from wrr_gn import process
    with (ROOT/"model_index.csv").open() as stream:
        row = next(r for r in csv.DictReader(stream) if r["id"]==key)
    if row["mode"]=="uniform":
        sys.path.insert(0,str(ROOT/"docs/analysis/wrr_rerun"))
        import wrr_archive
        from null_control import control_metrics
        wrr_archive.profile_metrics=control_metrics
    if row["mode"] not in ("inverse","uniform","matrix"):
        raise ValueError("Choose a fitted roughness profile in model_index.csv")
    work = out.resolve()/key
    data = work/"data"
    data.mkdir(parents=True,exist_ok=False)
    for f, name in ((ROOT/row["observations"],"observations.npz"),
                    (ROOT/row["settings"],"config.json"),
                    (ROOT/"anchors"/(key+".npz"),"anchor.npz")):
        shutil.copyfile(f,data/name)
    with np.load(ROOT/row["weights"],allow_pickle=False) as net, np.load(data/"anchor.npz",allow_pickle=False) as anchor:
        np.testing.assert_array_equal(anchor["n"].ravel(),net["_n"])
        np.testing.assert_array_equal(anchor["x"].ravel(),net["_x"])
    hashes = {"data/"+f.name:digest(f) for f in sorted(data.iterdir())}
    (work/"artifacts.json").write_text(json.dumps(hashes,indent=2)+"\n")
    options = json.loads((ROOT/"postprocessing"/(key+".json")).read_text())
    opts = {k: options[k] for k in ("alpha","threshold","fit","smoothing","delta","projection","rcond")}
    if skip:
        opts["alpha"] = 0.
    folder = process(work, workers=workers, published_profile=True, **opts)
    if not skip:
        ref = np.genfromtxt(ROOT/"profiles"/(key+".csv"),names=True,delimiter=",")
        y = np.genfromtxt(folder/"profiles.csv",names=True,delimiter=",")
        print("Largest absolute difference in final n",abs(ref["final"]-y["final"]).max())
        np.testing.assert_allclose(ref["final"], y["final"],rtol=0,atol=2e-5)
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--skip-gn",action="store_true",help="Set the GN step factor to zero before the final fit")
    args=parser.parse_args()
    replay(args.id,args.out,args.workers,args.skip_gn)
