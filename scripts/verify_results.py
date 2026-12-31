"""Recompute published scores, rank tests, postprocessing changes and peak decisions."""
import sys
import csv
from pathlib import Path
import json
import tempfile
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
sys.path.insert(0,str(ROOT/"docs/analysis/wrr_rerun"))
from paired_export import SEEDS, CASES, METRICS, audit, classify, knee, X, position_summary
from paper_tables import rows
from check_tables import check
from collect import publish

if not __debug__:
    raise RuntimeError("Run without Python optimization. Assertions are part of the audit.")

def same(value, expected, tol=2e-9):
    np.testing.assert_allclose(value,expected,atol=tol,rtol=1e-9)

def compare_files(left,right,indices):
    def by_key(path):
        lines=rows(path)
        values={tuple(r[k] for k in indices):r for r in lines}
        assert len(lines)==len(values)
        return values
    a,b=by_key(left),by_key(right)
    assert set(a)==set(b)
    for k in a:
        assert a[k].keys()==b[k].keys()
        for field,text in a[k].items():
            if field not in indices and text!=b[k][field]:
                same(float(text),float(b[k][field]))

def compare_methods(arrays):
    benchmark=rows(DATA/"figure6_s5_by_seed.csv")
    keys={(r["case"],r["method"],int(r["seed"])) for r in benchmark}
    assert len(keys)==len(benchmark)==160
    assert keys=={(case,method,seed) for case in CASES for method in audit.METHODS for seed in SEEDS}
    result=[]
    for rec in benchmark:
        family,a,sigma=CASES[rec["case"]]
        method=rec["method"]
        seed=int(rec["seed"])
        name={"FR-PINN":"fr","4D-Var":"var","ES-MDA":"es","NSGA-II":"nsga"}[method]
        suffix=rec["case"] if method=="NSGA-II" else family[0]+"_"+rec["case"].split("_")[1]
        key=f"{name}_{suffix}_s{seed}"
        y=arrays[key]
        assert y.shape==(500,) and np.isfinite(y).all()
        if method in ("4D-Var","ES-MDA"):
            y=audit.smooth_if_needed(y)
            same(y,arrays[key+"_smoothed"])
        if method=="FR-PINN":
            report=np.genfromtxt(ROOT/"profiles"/(key+".csv"),names=True,delimiter=",")
            same(report["final"],y)
        truth=audit.reference(4200,a,sigma,family)
        stats=audit.metric_row(truth,y,a,sigma==1000)
        same(stats,[float(rec[k]) for k in METRICS])
        result.append(dict(case=rec["case"],method=method,seed=seed,**dict(zip(METRICS,stats))))
    print("Verified nine profile metrics for each of 160 paired inversions.")
    return result

def check_matrix(arrays):
    settings={r["id"]:r for r in rows(ROOT/"model_index.csv")}
    matrix=[]
    for rec in rows(DATA/"profile_metrics.csv"):
        key=rec["id"]
        if rec["method"]!="FR-PINN" or rec["paper"] not in ("Fig6_S9","S10"):
            continue
        seed=int(rec["seed"])
        if seed not in (42,43,44) or not key.startswith(("fr_g_","fr_nm")):
            continue
        special=key.startswith("fr_g_") and seed==44
        model=("mps_s9_" if special else "")+key
        assert settings[model]["device"].startswith("mps" if seed==44 else "cuda")
        curve=("s10_" if special else "")+key
        y=arrays[curve+"_gn"]
        a,sigma=float(rec["amplitude"]),float(rec["sigma_m"])
        stats=audit.metric_row(audit.reference(4200,a,sigma),y,a,False)
        matrix.append(dict(amplitude=a,sigma_m=sigma,seed=seed,first_max_m=stats[5],width_ratio=stats[-1]))
    assert len(matrix)==48
    print("Verified assignments for the 16 Gaussian combinations in Table S9.")
    return matrix

def check_history(arrays):
    scores=[]
    with np.load(DATA/"nsga_history.npz",allow_pickle=False) as hist:
        for r in rows(ROOT/"paired_inputs.csv"):
            key=r["nsga"]
            f=hist[key+"_front_F"]
            i=knee(f)
            assert i==int(hist[key+"_knee_idx"])
            y=np.interp(X,hist[key+"_x_ctrl"],hist[key+"_front_X"][i])
            same(y,arrays[key])
            trajectory=hist[key+"_knee_f"]
            assert trajectory.shape==(100,2)
            same(trajectory[-1],f[i])
            scores.append(trajectory[[9,99]])
            with np.load(ROOT/r["input"]) as obs,np.load(DATA/"nsga_hydraulics"/(key+".npz")) as sim:
                same(sim["locs"], np.r_[0.,obs["obs_x"],10000.])
                same(sim["t"],obs["obs_t"])
                for j,(var,sd) in enumerate((("h",.003),("u",.010))):
                    bc=obs["bc_"+var]
                    truth=np.column_stack((bc[:,0],obs["obs_"+var].T,bc[:,1]))
                    same(np.sqrt(np.mean((truth-sim[var])**2))/sd,f[i,j])
    assert len(scores)==40
    print("NSGA-II median scaled RMSE for depth and velocity at 1,000 and 10,000 evaluations")
    print(np.median(scores,axis=0))

def check_gn(arrays):
    gains=[]
    for row in rows(DATA/"paired_nse.csv"):
        key="fr_"+row["case"]+"_s"+row["seed"]
        truth=arrays[key+"_reference"]
        before=audit.nse(truth,arrays[key+"_pre_gn"])
        after=audit.nse(truth,arrays[key+"_gn"])
        same([before,after,after-before],[float(row[k]) for k in ("nse_before","nse_after","change")],tol=2e-6)
        if row["active"]=="True":
            gains.append(after-before)
    print("NSE improved after GN in",sum(g>0 for g in gains),"of",len(gains),"active cases.")

def check_controls(arrays):
    results=rows(DATA/"controls.csv")
    assert len(results)==10
    with np.load(DATA/"controls.npz") as ctrl:
        for seed in SEEDS:
            for case,y in (("constant",ctrl[f"null_s{seed}_final"]),
                           ("gaussian_standard",arrays[f"fr_g_standard_s{seed}"])):
                row,=[r for r in results if r["case"]==case and int(r["seed"])==seed]
                flags=classify(y)
                for k,v in flags.items():
                    same(float(row[k]),v)
                print(case,seed,"peak increment",round(flags["max_increment"],7),
                      "alarm",flags["alarm"],"peak near center",flags["in_window"])

def main():
    with np.load(DATA/"profiles.npz",allow_pickle=False) as profiles:
        np.testing.assert_array_equal(X,profiles["x_m"])
        results=compare_methods(profiles)
        matrix=check_matrix(profiles)
        check_gn(profiles)
        check_history(profiles)
        check_controls(profiles)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        publish(work,results,matrix,paired=True)
        for name,fields in (("table_s9",["case","method"]),("table_s10",["amplitude","sigma_m"]),
                            ("s10_by_seed",["amplitude","sigma_m","seed"])):
            compare_files(work/(name+".csv"),DATA/(name+".csv"),fields)
        (work/"profile_metrics.csv").write_bytes((DATA/"profile_metrics.csv").read_bytes())
        position_summary(work)
        compare_files(work/"position_means.csv",DATA/"position_means.csv",["center_m"])
        compare_files(work/"position_spearman.csv",DATA/"position_spearman.csv",["predictor","metric"])
        check(work/"tables",DATA)
    print("Verified Table S8, Table S9 and the Spearman tests.")
    import supplement_checks
    supplement_checks.main()

if __name__=="__main__":
    main()
