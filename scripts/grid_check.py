"""Hydraulic mesh convergence on the Standard Gaussian benchmark."""
import logging
import sys
import os
import csv
import tempfile
from pathlib import Path
import numpy as np
import argparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
REFERENCE="pyclaw_solution_gaussian_A0p050_mu4200m_sigma300m_T2h_hu_nx16000_dt10s.npy"


def compare(field, ref):
    keep=(ref["x"]>=3000.)&(ref["x"]<=6000.)
    x=ref["x"][keep]
    n=len(field["x"])
    np.testing.assert_allclose(ref["t"],field["t"],atol=1e-8,rtol=0)
    row={"cells":n,"dx_m":10000/n}
    for label in ("depth","unit_discharge"):
        def get(d):
            return d["h"] if label=="depth" else d["h"]*d["u"]
        true=get(ref)[:,keep]
        coarse=np.stack([np.interp(x,field["x"],y) for y in get(field)])
        row[label+"_error_percent"]=100*np.linalg.norm(coarse-true)/np.linalg.norm(true)
        print(n,label,row[label+"_error_percent"],"final",100*np.linalg.norm(coarse[-1]-true[-1])/np.linalg.norm(true[-1]),flush=True)
    return row


def calculate(truth, out):
    import pyclaw_solver as solver
    logging.disable(logging.INFO)
    ref=np.load(truth/REFERENCE,allow_pickle=True).item()
    assert ref["h"].shape==(721,16000)
    out.mkdir(parents=True,exist_ok=False)
    solver.ANOMALY_TYPE="gaussian"
    results=[]
    for n in (500,1000,2000,4000,8000):
        initial=Path.cwd()
        with tempfile.TemporaryDirectory(dir=out) as folder:
            try:
                os.chdir(folder)
                data=solver.run_simulation(override_bumps=[(.05,4200.,300.)],
                    output_dir=str(Path(folder)/"frames"),solution_path=str(Path(folder)/"data.npy"),
                    ic_path=None,main_num_output_times=1080,num_cells=n,write_output=False)
                results.append(compare(data,ref))
            finally:
                os.chdir(initial)
    with (out/"grid_convergence.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    opt=ap.parse_args()
    calculate(opt.truth.resolve(),opt.out.resolve())
