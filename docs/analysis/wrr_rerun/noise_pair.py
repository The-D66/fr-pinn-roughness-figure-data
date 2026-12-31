"""Run one paired noise-sensitivity replicate using the frozen WRR release.
The argument names are the original benchmark IDs. Keep each training and GN archive.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys

SEEDS = (42, 43, 44, 48, 49)
CASES = ('fr_g_standard', 'fr_g_extreme', 'null')
SIGMA = (0.010, 0.030)
SWEEP_SEEDS = (42, 43, 44)
NOISE_LEVELS = {'high': SIGMA, 'n20': (0.020, 0.040), 'n50': (0.050, 0.050)}


def run(args):
    root, truth, folder = args.release.resolve(), args.truth.resolve(), args.out.resolve()
    prefix, seed = args.id.rsplit('_s', 1)
    assert prefix in CASES and int(seed) in SEEDS and args.workers > 0
    level = getattr(args, 'level', 'high')
    sigma = NOISE_LEVELS[level]
    if level != 'high' and int(seed) not in SWEEP_SEEDS:
        raise ValueError('Use a common seed for the four-level sensitivity test')
    for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[env] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path[:0] = [str(root/'src'),str(root/'docs/analysis/wrr_rerun')]
    import wrr_archive as archive
    import torch
    from run_noise_sweep import train_config
    from wrr_gn import process
    from null_control import control_metrics
    cfg = json.loads((root/'settings'/(args.id+'.json')).read_text())
    assert cfg['seed'] == cfg['noise_seed'] == int(seed)
    assert cfg['noise_protocol']=='station-v2' and cfg['noise_scope']=='all'
    assert (cfg['noise_sigma_h'], cfg['noise_sigma_u']) == (.003, .010)
    assert not cfg['denoise'] and not cfg['grad_time_smooth_window']
    with (root/'truth_index.csv').open() as f:
        index = next(r for r in csv.DictReader(f) if r['truth']==truth.name)
    assert cfg['physics_bumps']==[[float(index[k]) for k in ('amplitude','center_m','sigma_m')]]
    assert index['shape']=='gaussian'
    actual = archive.digest(truth)
    if actual != index['original_sha256']:
        # Regenerated references may differ in encoding. Require gauge check metadata.
        meta = json.loads(truth.with_suffix('.json').read_text())
        if not (args.allow_regenerated and meta['filename']==truth.name and
                meta['original_sha256']==index['original_sha256'] and meta['actual_sha256']==actual and
                max(meta['max_abs_diff'].values()) <= 1.e-6):
            raise ValueError('Check local reference against archived gauges first')
    if prefix=='null':
        assert cfg['physics_bumps'][0][0]==0.
        archive.profile_metrics=control_metrics
    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError('This run was scheduled on CUDA')
    cfg.update(name='wrr_'+level+'_'+args.id, data_path=str(truth), kernel_num_workers=args.workers,
               noise_sigma_h=sigma[0], noise_sigma_u=sigma[1])
    case = folder/args.id
    case.mkdir(exist_ok=False,parents=True)
    shutil.copy2(__file__,case)
    archive.write_json(case/'settings.json',cfg)
    os.chdir(case)
    training = train_config(cfg,case/'training')
    assert archive.verify(training)['epochs']==24000
    post = process(training,workers=args.workers,fit=True)
    metrics = json.loads((post/'metrics.json').read_text())
    for src in (training/'data/observations.npz', training/'data/anchor.npz', post/'profiles.csv',
                post/'post_manifest.json', post/'metrics.json'):
        shutil.copy2(src,case)
    archive.write_json(case/'result.json',dict(id=args.id,level=level,epochs=24000,metrics=metrics,
                  truth_sha256=actual,run=str(training.relative_to(case)),post=str(post.relative_to(case)),
                  sha256={p.name:archive.digest(p) for p in case.iterdir() if p.is_file()}))
    print('verified',args.id,metrics['final'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('id',choices=[f'{case}_s{s}' for case in CASES for s in SEEDS])
    for k in ('release','truth','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--level',choices=tuple(NOISE_LEVELS),default='high')
    p.add_argument('--cuda',action='store_true')
    p.add_argument('--allow-regenerated',action='store_true')
    run(p.parse_args())
