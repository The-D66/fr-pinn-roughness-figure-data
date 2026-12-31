"""Evaluate the constant-background negative control with the five paired FR-PINN seeds.

Run from an isolated working directory. The PINN code and postprocessing come from
the frozen revision release. Only the reporter is replaced for a constant reference.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import numpy as np
from scipy.signal import find_peaks

def control_metrics(profile, anchor=None, cfg=None):
    if cfg is not None:
        assert cfg['physics_bumps'][0][0]==0
        np.testing.assert_allclose(anchor['reference'],.03,rtol=0,atol=1e-8)
    n=np.asarray(profile,dtype=float).reshape(500)
    assert np.isfinite(n).all()
    d=n-.03
    peaks,props=find_peaks(d,height=.025,prominence=.005,width=(1.5,None))
    return dict(peak_increment=float(d.max()),rmse=float(np.sqrt((d**2).mean())),
                bias=float(d.mean()),mae=float(abs(d).mean()),alarm=bool(len(peaks)),
                peaks=peaks.tolist(),height=.025,prominence=.005,width_intervals=1.5)

def main(a):
    sys.path.insert(0,str(a.release.resolve()/'src'))
    import torch
    import wrr_archive as archive
    from run_noise_sweep import train_config
    from wrr_gn import process
    assert torch.cuda.is_available()
    assert archive.digest(a.truth)==getattr(a, 'verified_digest', '2347eeb1c10985ddd89c8edc9019ced4f98496621908f123b18bb7cfe8e98625')
    n=np.load(a.truth.parent/'n_true.npy')
    assert n.shape==(16000,) and np.all(n==.03)
    data=np.load(a.truth,allow_pickle=True).item()
    assert all(data[v].shape==(721,16000) and np.isfinite(data[v]).all() for v in ['h','u'])
    np.testing.assert_allclose(data['t'], np.arange(721)*10.)
    del data
    archive.profile_metrics=control_metrics
    key='fr_g_standard_s'+str(a.seed)
    cfg=json.loads((a.release/'settings'/(key+'.json')).read_text())
    assert cfg['seed']==cfg['noise_seed']==a.seed and cfg['noise_protocol']=='station-v2'
    assert cfg['physics_bumps']==[[.05,4200.,300.]]
    cfg['physics_bumps'][0][0]=0.
    cfg.update(name='wrr_null_s'+str(a.seed),data_path=str(a.truth.resolve()),kernel_num_workers=3)
    root=a.out.resolve()
    case=root/('null_s'+str(a.seed))
    case.mkdir(exist_ok=True,parents=True)
    shutil.copy2(__file__,case)
    archive.write_json(case/'settings.json',cfg)
    if (case/'result.json').exists():
        raise FileExistsError(case)
    os.chdir(case)
    run=train_config(cfg,root/'training')
    info=archive.verify(run)
    assert info['epochs']==24000
    post=process(run,workers=3,fit=True)
    metrics=json.loads((post/'metrics.json').read_text())
    for src in (run/'data/observations.npz',run/'data/anchor.npz',post/'profiles.csv',post/'post_manifest.json',post/'metrics.json'):
        shutil.copy2(src,case)
    archive.write_json(case/'result.json',dict(seed=a.seed,metrics=metrics,epochs=info['epochs'],
                run=os.path.relpath(run,case),post=os.path.relpath(post,case),
                sha256={p.name:archive.digest(p) for p in case.iterdir() if p.is_file()}))
    print('verified',a.seed,metrics['final'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('release','paired','truth','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed',type=int,required=True,choices=[42,43,44,48,49])
    main(p.parse_args())
