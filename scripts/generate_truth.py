"""Recompute the 16,000-cell hydraulic reference for a selected experiment."""
import argparse
import csv
from pathlib import Path
import tempfile
import sys
import hashlib
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WRR = ROOT / "docs/analysis/wrr_rerun"
sys.path[:0] = [str(ROOT / "src"), str(WRR)]


def table(name):
    with (ROOT/name).open() as stream:
        return list(csv.DictReader(stream))


def selected(key):
    if key.startswith(("high_", "n20_", "n50_")):
        key=key.split("_",1)[1]
    if key.startswith("nsga_"):
        task=json.loads((ROOT/"nsga/inputs.json").read_text())[key]
        key="fr_"+task["paired"]
    if key.startswith("null_s"):
        return "truth.npy"
    tasks = {d["id"]: d for d in table("docs/analysis/wrr_rerun/plan.csv")}
    if key in tasks:
        task = tasks[key]
        return tasks[task.get("requires") or key]["truth"]
    raise KeyError(key)


def run(name, out):
    spec = next(item for item in table("truth_index.csv") if item["truth"] == name)
    sha = spec["original_sha256"]
    target = out / name
    if target.exists():
        raise FileExistsError(target)
    out.mkdir(parents=True, exist_ok=True)
    initial = Path.cwd()
    with tempfile.TemporaryDirectory(dir=out) as directory:
        try:
            os.chdir(directory)
            import pyclaw_solver as solver
            solver.ANOMALY_TYPE = spec["shape"]
            params = tuple(float(spec[k]) for k in ("amplitude", "center_m", "sigma_m"))
            data = solver.run_simulation(override_bumps=[params], output_dir=str(Path(directory)/'frames'),
                     solution_path=str(Path(directory)/name), ic_path=None,
                     main_num_output_times=1080, num_cells=16000, write_output=False)
            assert data["u"].shape == data["h"].shape == (721, 16000)
            idx = [0, *[np.abs(data["x"]-x).argmin() for x in range(1000, 10000, 1000)], 15999]
            diff = {}
            with np.load(ROOT/"reference_gauges.npz", allow_pickle=False) as gauges:
                for field, values in (("t",data["t"]), ("x",data["x"][idx]),
                                      ("h",data["h"][:,idx].T), ("u",data["u"][:,idx].T)):
                    reference = gauges[sha+"_"+field]
                    diff[field] = float(np.max(np.abs(values-reference)))
                    np.testing.assert_allclose(values, reference, rtol=1e-7, atol=1e-8)
            (Path(directory)/name).rename(target)
        finally:
            os.chdir(initial)
    if name == "truth.npy":
        np.save(out / "n_true.npy", np.full(16000,.03))
    encoded = hashlib.sha256(target.read_bytes()).hexdigest()
    info = {"filename":name, "actual_sha256":encoded, "original_sha256":sha, "max_abs_diff":diff}
    target.with_suffix(".json").write_text(json.dumps(info, indent=2)+"\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", help="Run ID such as fr_g_standard_s42, or all")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    names = [r["truth"] for r in table("truth_index.csv")] if options.id=="all" else [selected(options.id)]
    for filename in names:
        run(filename, options.out.resolve())
