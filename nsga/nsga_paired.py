"""Paired NSGA-II. Run from the release built by nsga_prepare.py."""
from pathlib import Path
import argparse, contextlib, hashlib, json, logging, multiprocessing as mp
import os, platform, sys, time
import numpy as np
import paired_solver as op
import nsga2_baseline as ns
import pymoo

HERE=Path(__file__).resolve().parent
TASKS=json.loads((HERE/'inputs.json').read_text())
X_CTRL=np.linspace(0.,10000.,201)
assert pymoo.__version__=='0.6.2'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def setup(task):
    global si
    path=HERE/'inputs'/(task+'.npz')
    assert sha(path)==TASKS[task]['sha256']
    cfg=dict(da_bc_mode='boundary_station',da_boundary_obs=True,da_inputs_npz=str(path))
    with open(os.devnull,'w') as f, contextlib.redirect_stdout(f):
        si=op._si_inputs(cfg,list(range(0,10001,1000)))
    assert si['h_obs'].shape==si['u_obs'].shape==(721,11)
    assert si['main_tfinal']==7200 and si['t_shift']==0
    logging.getLogger('pyclaw').setLevel(logging.WARNING)

def forward(x):
    return op._run_pyclaw_dynamic_observations(
        x, X_CTRL, si['times'], si['model_locs'], 2000, fwd_output_times=720,
        ic_field=si['ic_field'],bc_state_func=si['bc_state_func'],
        main_tfinal=si['main_tfinal'],t_shift=si['t_shift'],write_output=False)

def evaluate(x):
    start=time.perf_counter()
    h,u=forward(x)
    f1=np.sqrt(np.mean((h-si['h_obs'])**2))/ns.SIGMA_H_FIX
    f2=np.sqrt(np.mean((u-si['u_obs'])**2))/ns.SIGMA_U_FIX
    if not np.isfinite(f1+f2):
        raise ValueError('Nonfinite forward result')
    return (f1,f2,time.perf_counter()-start)

def test():
    setup('nsga_gaussian_standard_s42')
    print('Background',evaluate(np.full(201,0.03)),flush=True)
    print('Initial profile',evaluate(ns._prior_sample_matrix(1,201,.03,.25,.03,42,201)[0]),flush=True)

def dump(path,**kv):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        if path.suffix=='.json':
            f.write((json.dumps(kv,indent=2,allow_nan=False)+'\n').encode())
        else:
            np.savez_compressed(f,**kv)
    tmp.replace(path)

def run(task,out,workers):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.termination import get_termination
    import scipy
    import fcntl
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    setup(task)
    seed=TASKS[task]['seed']
    digests={p.name:sha(p) for p in HERE.glob('*.py')}
    spec=dict(id=task,method='NSGA-II',protocol='station-v2',seed=seed,
              observations_sha256=TASKS[task]['sha256'],truth_sha256=TASKS[task]['truth_sha256'],
              controls=201,bounds=[.03,.25],pop=100,generations=100,init='prior',
              sigma_h=ns.SIGMA_H_FIX,sigma_u=ns.SIGMA_U_FIX,prior_std=ns.PRIOR_STD,
              prior_sigma_m=ns.PRIOR_SIGMA_M,sbx_eta=ns.SBX_ETA,sbx_prob=ns.SBX_PROB,
              pm_eta=ns.PM_ETA,pm_prob=ns.PM_PROB,prob_var=ns.PROB_VAR_K/201,
              nx=2000,nt=721,boundary_obs=True,initial='background_oi',bc='boundary_station',
              location_m=si['model_locs'].tolist(),pymoo=pymoo.__version__,numpy=np.__version__,
              scipy=scipy.__version__,python=platform.python_version(),sources=digests)
    conf=out/'settings.json'
    if conf.exists():
        assert json.loads(conf.read_text())==spec
    else:
        dump(conf,**spec)
    if (out/'result.json').exists():
        for file,checksum in json.loads((out/'result.json').read_text())['files'].items():
            assert sha(out/file)==checksum
        return
    alg=NSGA2(pop_size=100,sampling=ns.make_prior_sampling(201,.03,.25,.03,seed,201),
              crossover=SBX(eta=ns.SBX_ETA,prob=ns.SBX_PROB),
              mutation=PM(eta=ns.PM_ETA,prob=ns.PM_PROB,prob_var=ns.PROB_VAR_K/201),
              eliminate_duplicates=True)
    alg.setup(Problem(n_var=201,n_obj=2,xl=.03,xu=.25),
              termination=get_termination('n_gen',100),seed=seed,verbose=False)
    print(time.strftime('%F %T'),task,'start',workers,flush=True)
    histories=[]
    gen=0
    started=time.time()
    ctx=mp.get_context('spawn' if sys.platform=='darwin' else 'fork')
    with ctx.Pool(workers,initializer=setup,initargs=(task,)) as pool:
        while alg.has_next():
            gen+=1
            batch=alg.ask()
            x=batch.get('X')
            assert x.shape==(100,201) and np.all((.03<=x)&(x<=.25))
            journal=out/f'g{gen:03d}.npz'
            if journal.exists():
                with np.load(journal) as d:
                    np.testing.assert_array_equal(d['X'],x)
                    f=d['F']
            else:
                tick=time.perf_counter()
                vals=np.asarray(pool.map(evaluate,x,chunksize=1))
                f=vals[:,:2].copy()
                dump(journal,X=x,F=f,cpu_seconds=vals[:,2],seconds=time.perf_counter()-tick)
            assert f.shape==(100,2) and np.all(np.isfinite(f))
            batch.set('F',f)
            alg.tell(infills=batch)
            front=alg.opt
            fx,ff=front.get('X'),front.get('F')
            idx=ns._knee_index(ff)
            histories.append((fx[idx],ff[idx],len(ff),ff.min(axis=0)))
            elapsed=round(time.time()-started,1)
            dump(out/'progress.json',id=task,gen=gen,fwd=gen*100,at=time.time(),elapsed=elapsed,
                 pid=os.getpid(),host=platform.node(),workers=workers,knee=ff[idx].tolist())
            print(time.strftime('%F %T'),task,'gen',gen,'elapsed',elapsed,'s','front',len(ff),'knee',ff[idx],flush=True)
    assert gen==100
    front=alg.result().opt
    x,f=front.get('X'),front.get('F')
    idx=ns._knee_index(f)
    np.testing.assert_array_equal(x[idx],histories[-1][0])
    h,u=forward(x[idx])
    check=np.array([np.sqrt(np.mean((h-si['h_obs'])**2))/.003,
                    np.sqrt(np.mean((u-si['u_obs'])**2))/.01])
    np.testing.assert_allclose(check,f[idx],rtol=1e-12,atol=1e-12)
    pred=np.interp(np.linspace(0.,10000.,500),X_CTRL,x[idx])
    np.save(out/'n_pred.npy',pred)
    dump(out/'pareto.npz',front_X=x,front_F=f,knee_idx=idx,x_ctrl=X_CTRL,
         knee_n=np.stack([z[0] for z in histories]),knee_f=np.stack([z[1] for z in histories]),
         sizes=np.asarray([z[2] for z in histories]),min_f=np.stack([z[3] for z in histories]))
    dump(out/'knee_hydraulics.npz',h=h,u=u,t=si['times'],locs=si['model_locs'])
    files={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.npz','.json','.npy')}
    dump(out/'result.json',id=task,host=platform.node(),workers=workers,
         observations_sha256=spec['observations_sha256'],n_fwd=10000,gen=gen,
         knee_idx=int(idx),knee_f=f[idx].tolist(),files=files)
    print(time.strftime('%F %T'),task,'verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('queue',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,required=True)
    a=p.parse_args()
    pending=[k for k in a.queue.read_text().split() if k in TASKS]
    assert len(pending)==len(set(pending))==len(a.queue.read_text().split())
    for key in pending:
        assert sha(HERE/'inputs'/(key+'.npz'))==TASKS[key]['sha256']
    while True:
        keys=a.queue.read_text().split()
        assert keys and len(set(keys))==len(keys) and set(keys)<=set(TASKS)
        todo=[k for k in keys if not (a.out/k/'result.json').exists()]
        if not todo:
            print(time.strftime('%F %T'),'queue complete',flush=True)
            break
        run(todo[0],a.out/todo[0],a.workers)
