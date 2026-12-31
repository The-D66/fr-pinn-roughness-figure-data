"""Replay the separate Standard Gaussian sensitivity runs for Figure S3."""
import argparse
import json
import sys
from pathlib import Path
import os
import csv
import hashlib
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"nsga_sensitivity"
sys.path.insert(0,str(SOURCE))
CONFIG=json.loads((SOURCE/"settings.json").read_text())


def scores():
    with (ROOT/"data/nsga_sensitivity.csv").open() as f:
        data=list(csv.DictReader(f))
    with np.load(SOURCE/"solutions.npz",allow_pickle=False) as stored:
        for r in data:
            k=r["arm"]
            y=stored[k]
            t=stored["reference"]
            i=int(stored[k+"_knee_idx"])
            np.testing.assert_allclose(y,np.interp(stored["x"],stored[k+"_x_ctrl"],
                                             stored[k+"_front_X"][i]),atol=1e-8)
            nse=1-np.mean((y-t)**2)/np.var(t)
            assert abs(nse-float(r["nse"]))<=.000051
            np.testing.assert_allclose(stored[k+"_front_F"][i],
                      [float(r[j]) for j in ("knee_f1","knee_f2")],rtol=0.,atol=.000051)
    assert len(data)==18 and {r["arm"] for r in data}==set(CONFIG)
    print("13 distinct searches verified for the 18 sensitivity points in Figure S3.")


def forward(ns,cfg,arm):
    field=np.load(cfg["data_path"],allow_pickle=True).item()
    locs=np.array(cfg["layout"],dtype=float)
    times,(h,u),_=ns._build_observations(field,locs,cfg)
    q_times,q=ns._build_qin_arrays(field,locs,cfg)
    with np.load(SOURCE/"solutions.npz") as arc:
        x=arc[arm+"_x_ctrl"]
        i=int(arc[arm+"_knee_idx"])
        profile=arc[arm+"_front_X"][i]
        ref=arc[arm+"_front_F"][i]
    ns._set_worker_state(dict(x_ctrl=x,free_mask=np.ones(len(x),bool),
        h_obs=h,u_obs=u,sigma_h=ns.SIGMA_H_FIX,sigma_u=ns.SIGMA_U_FIX,nx=cfg["da_nx"],
        fwd_output_times=cfg["da_forward_output_times"],da_times=times,
        sensor_locs=locs,q_times=q_times,q_est=q,n_base=.03))
    a,b,_,ok,error=ns._eval_free(profile)
    assert ok,error
    np.testing.assert_allclose([a,b],ref,rtol=1e-6,atol=1e-6)
    print(arm,"scaled RMSE",a,b)


def main(args):
    if not args.truth:
        if args.run:
            raise ValueError("Supply the directory of locally simulated reference fields.")
        scores()
        return
    cfg=dict(CONFIG[args.arm])
    ref=(args.truth/cfg["data_path"]).resolve()
    if hashlib.sha256(ref.read_bytes()).hexdigest()!="16a9ac87f27e9513e330be9cc622323e2a23512230484ee303986eb5334f8d44":
        raise ValueError("This test uses the archived Standard Gaussian reference encoding.")
    cfg.update(data_path=str(ref),nsga2_workers=args.workers)
    if args.arm=="frozen":
        import original_default as ns
    else:
        import nsga2_baseline as ns
    if not args.run:
        with tempfile.TemporaryDirectory() as tmp:
            here=Path.cwd()
            try:
                os.chdir(tmp)
                forward(ns,cfg,args.arm)
            finally:
                os.chdir(here)
        return
    out=args.run.resolve()/args.arm
    out.mkdir(parents=True,exist_ok=False)
    os.chdir(out)
    cfg["nsga2_ckpt_dir"]=str(out)
    y=ns.run_nsga2_inversion(cfg)
    np.save("n_pred.npy",y)
    d=cfg["_nsga2_diag"]
    np.savez_compressed("front.npz",**{k:d[k] for k in ("front_X","front_F","knee_idx","x_ctrl")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",nargs="?",choices=tuple(CONFIG),default="frozen")
    p.add_argument("--truth",type=Path,help="Run one forward simulation for the selected solution")
    p.add_argument("--run",type=Path,help="Output root for a full optimizer rerun (10,000 evaluations)")
    p.add_argument("--workers",type=int,default=1)
    main(p.parse_args())
