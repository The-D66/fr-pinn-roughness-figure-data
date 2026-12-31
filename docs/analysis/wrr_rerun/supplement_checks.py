"""Recompute Tables S10 and S11 from the archived benchmark and higher-noise profiles.
Use --out to export per-run scores and the corresponding table rows to a separate folder.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/'data'
sys.path.insert(0,str(ROOT/'docs/analysis/metrics'))
import recheck as score

SEEDS = (42,43,44,48,49)
METHODS = dict(fr='FR-PINN',var='4D-Var',es='ES-MDA',nsga='NSGA-II')
SWEEP_SEEDS = (42,43,44)
LEVELS = (('',.003,.010),('high_',.010,.030),('n20_',.020,.040),('n50_',.050,.050))
CASES = dict(fr_g_standard='Standard Gaussian',fr_g_extreme='Extreme Gaussian',null='Uniform')


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def table(path, items):
    with path.open('w', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(items[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(items)


def mean(records, key):
    return float(np.mean([r[key] for r in records]))


def smoothing():
    """Common smoothing is evaluated after GN but before any terminal amplitude fit."""
    records=[]
    bench={(r['case'],int(r['seed']),r['method']):r for r in rows(DATA/'figure6_s5_by_seed.csv')}
    design={k:(a,s) for k,a,s in score.CASES}
    with np.load(DATA/'profiles.npz',allow_pickle=False) as archive:
        for pair in rows(ROOT/'paired_inputs.csv'):
            shape,case=pair['case'].split('_')
            ref=score.reference(4200,*design[case],shape)
            for tag,method in METHODS.items():
                name=pair[tag]
                raw=archive[name+'_gn' if tag=='fr' else name]
                filtered=score.smooth_if_needed(raw)
                if tag=='fr':
                    stored=np.genfromtxt(ROOT/'profiles'/(name+'.csv'),names=True,delimiter=',')
                    np.testing.assert_allclose(stored['gn'],raw,atol=1e-10,rtol=0)
                    np.testing.assert_allclose(stored['base'],filtered,atol=1e-10,rtol=0)
                if tag in ('es','var'):
                    np.testing.assert_allclose(archive[name+'_smoothed'],filtered,atol=1e-10,rtol=0)
                published=archive[name] if tag in ('fr','nsga') else filtered
                old=bench[pair['case'],int(pair['seed']),method]
                np.testing.assert_allclose(score.nse(ref,published),float(old['NSE']),atol=1e-10,rtol=0)
                records.append(dict(id=name,case=pair['case'],seed=pair['seed'],method=method,
                                    nse_before=score.nse(ref,raw),nse_after=score.nse(ref,filtered),
                                    smoothed=int(filtered is not raw),nse_benchmark=score.nse(ref,published)))
    assert len({r['id'] for r in records})==len(records)==160
    summary=[]
    for method in METHODS.values():
        group=[r for r in records if r['method']==method]
        assert len(group)==40 and {int(r['seed']) for r in group}==set(SEEDS)
        summary.append(dict(method=method,before=mean(group,'nse_before'),after=mean(group,'nse_after'),
                            count=sum(r['smoothed'] for r in group),benchmark=mean(group,'nse_benchmark')))
    return records,summary


def noise(levels=LEVELS, seeds=SWEEP_SEEDS):
    """Use the published peak score for known anomalies and the independent, reach-wide S4.2 rule."""
    records=[]
    table_rows=[]
    models={r['id']:r for r in rows(ROOT/'model_index.csv')}
    benchmark={r['case']+'_s'+r['seed']:r for r in rows(DATA/'figure6_s5_by_seed.csv')
               if r['method']=='FR-PINN'}
    blanks={int(r['seed']):r for r in rows(DATA/'controls.csv') if r['case']=='constant'}
    for case,label in CASES.items():
        for prefix,sh,su in levels:
            group=[]
            for seed in seeds:
                base=case+'_s'+str(seed)
                key=prefix+base
                m=models[key]
                assert int(m['seed'])==seed and m['device']==models[base]['device']=='cuda'
                cfg=json.loads((ROOT/m['settings']).read_text())
                assert (cfg['noise_sigma_h'],cfg['noise_sigma_u'])==(sh,su)
                with np.load(ROOT/m['observations'],allow_pickle=False) as obs:
                    meta=json.loads(str(obs['meta']))
                    assert (meta['sigma_h'],meta['sigma_u'],meta['seed'])==(sh,su,seed)
                    if prefix:
                        with np.load(ROOT/models[base]['observations'],allow_pickle=False) as old:
                            assert json.loads(str(old['meta']))['truth_sha256']==meta['truth_sha256']
                            for name in ('ic_h','ic_u','q_est'):
                                assert np.isfinite(obs[name]).all() and not np.array_equal(obs[name],old[name])
                profile=np.genfromtxt(ROOT/'profiles'/(key+'.csv'),names=True,delimiter=',')
                np.testing.assert_allclose(profile['x_m'],score.X,atol=1e-9,rtol=0)
                y=profile['final']
                assert y.shape==(500,) and np.isfinite(y).all()
                post=json.loads((ROOT/'postprocessing'/(key+'.json')).read_text())
                assert post['threshold']==.775 and post['gate_thr']==.73 and post['fit']
                assert post['active']==(post['conc_pre']>=.775)
                assert post['gated']==(post['conc']<.73)
                if not post['active']:
                    np.testing.assert_allclose(profile['pre_gn'],profile['gn'],atol=1e-10,rtol=0)
                np.testing.assert_allclose(score.smooth_if_needed(profile['gn']),profile['base'],atol=1e-10,rtol=0)
                np.testing.assert_allclose(np.clip(.03+post['s']*(profile['base']-.03),.0301,.2499),y,
                                           atol=1e-10,rtol=0)
                peak_ids=find_peaks(y-.03,height=.025,prominence=.005,width=1.5)[0]
                alarm=int(len(peak_ids)>0)
                nse=err=peak_error=''
                if case!='null':
                    amp,_,sig=cfg['physics_bumps'][0]
                    truth=score.reference(4200,amp,sig)
                    np.testing.assert_allclose(profile['truth'],truth,atol=1.e-7,rtol=0)
                    metric=score.metric_row(truth,y,amp,False)
                    nse,err,peak_error=metric[0],metric[4],100*(1-metric[3])
                    if not prefix:
                        ref=benchmark[base.replace('fr_g_','gaussian_')]
                        np.testing.assert_allclose([nse,err,peak_error],[float(ref['NSE']),
                            float(ref['location_S9_m']),100*(1-float(ref['amplitude_accuracy']))],rtol=0,atol=1.e-8)
                else:
                    np.testing.assert_allclose(profile['truth'],.03,atol=1.e-8,rtol=0)
                    if not prefix:
                        assert alarm==int(blanks[seed]['alarm'])
                group.append(dict(id=key,case=label,seed=seed,sigma_h_m=sh,sigma_u_m_s=su,
                         nse=nse,center_error_m=err,peak_error_pct=peak_error,
                         alarm=alarm,max_increment=y.max()-.03,peaks=len(peak_ids),
                         gn_applied=int(post['active']),smoothed=int(post['gated']),amplitude_factor=post['s'],
                         pre_gn_increment=profile['pre_gn'].max()-.03,post_gn_increment=profile['gn'].max()-.03,
                         before_fit_increment=profile['base'].max()-.03))
            records.extend(group)
            metrics={k:mean(group,k) if case!='null' else '' for k in ('nse','center_error_m','peak_error_pct')}
            table_rows.append(dict(case=label,sigma_h_mm=round(1000*sh),sigma_u_m_s=su,**metrics,
                              alarms=sum(r['alarm'] for r in group),runs=len(group)))
    assert len({r['id'] for r in records})==len(records)==len(CASES)*len(levels)*len(seeds)
    return records,table_rows


def main():
    parse=argparse.ArgumentParser(description=__doc__)
    parse.add_argument('--out',type=Path)
    parse.add_argument('--smoothing-only',action='store_true')
    args=parse.parse_args()
    if args.out:
        args.out.mkdir(exist_ok=True,parents=True)
    for name,check in (("supplement_s10",smoothing),("supplement_s11",noise),
                       ("noise_five_seed",lambda: noise(LEVELS[:2],SEEDS))):
        if name!="supplement_s10" and args.smoothing_only:
            break
        run,summary=check()
        for suffix,items in (('_runs',run),('',summary)):
            filename=f'{name}{suffix}.csv'
            if args.out:
                table(args.out/filename,items)
            else:
                ref=rows(DATA/filename)
                assert len(ref)==len(items)
                for row,old in zip(items,ref):
                    assert row.keys()==old.keys()
                    for k,v in row.items():
                        if isinstance(v,str):
                            assert v==old[k]
                        else:
                            np.testing.assert_allclose(v,float(old[k]),atol=1e-8,rtol=0)
        print({'supplement_s10':'Table S10','supplement_s11':'Table S11','noise_five_seed':'Five-seed check'}[name],len(run),'profiles')
        for row in summary:
            print(' '.join(f'{v:.5g}' if isinstance(v,float) else str(v) for v in row.values()))


if __name__=='__main__':
    main()
