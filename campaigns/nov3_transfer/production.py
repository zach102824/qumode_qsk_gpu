"""Run the checkpointed paired Nov3 campaign, prioritizing the first test batch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
sys.path[:0] = [str(ROOT),str(ROOT/'src'),str(ROOT/'summaries/angle_transfer_L3')]

import numpy as np
from scipy.optimize import minimize
from qumode_qsk_gpu import gradients, runtime
from production_reference import Circuits, GRID, ReferenceSolver, atomic_npz, cpu
from matched_fidelity_refits import angles, covariates
from n6_objective_study import loss_function

SIZES = tuple(range(6,25,3))
DEPTHS = tuple(range(1,7))
DEVICES = (0,1)
CACHE = 18
DEFAULT = ROOT/'runs/nov3_transfer_production'


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def manifest():
    fields = np.r_[np.linspace(.10,.35,15,endpoint=False),np.linspace(.35,1.5,85)]
    fields = np.random.default_rng(76060317).permutation(fields)
    sources = list(Path(__file__).parent.glob('production*.py'))
    sources += list((ROOT/'src/qumode_qsk_gpu').glob('*.py'))
    sources += [ROOT/'cpu_oracle/src'/file for file in ('hamiltonian.py','kernels_numba.py','entropy.py')]
    sources += [ROOT/'summaries/angle_transfer_L3'/file for file in (
        'n6_objective_study.py','matched_fidelity_refits.py','entropy_gpu_n24_pilot.py')]
    return dict(
        version='nov3-spectral-fidelity-100-v1',grid=GRID.tolist(),depths=DEPTHS,
        training=[dict(seed=760600000+i,normalized_field=float(x)) for i,x in enumerate(fields)],
        cohorts={str(n):{cohort:[760000000+100000*n+1000*group+i for i in range(count)]
                         for group,(cohort,count) in enumerate((('refit',100),('A',500),('B',500)),1)}
                 for n in SIZES},
        fit_iterations=100, gtol=1e-6,
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
    )


def stage(out,name,**details):
    status=dict(stage=name,pid=os.getpid(),updated_unix=time.time(),**details)
    write_json(out/'status.json',status)
    print(json.dumps(status),flush=True)


def reference_file(out,n,seed):
    return out/'references'/f'N{n}'/f'{seed}.npz'


def load_ref(out,n,seed):
    with np.load(reference_file(out,n,seed),allow_pickle=False) as data:
        return dict(data)


def train_transfer(out,plan):
    path = out/'transfer.json'
    if path.exists():
        return json.loads(path.read_text())
    fields = np.array([d['normalized_field'] for d in plan['training']])
    models = []
    for d in plan['training']:
        J = cpu.make_J(6,d['seed'])
        J /= np.linalg.norm(J)/np.sqrt(6)
        m = cpu.Model(6,d['seed'],d['normalized_field'],J=J,compute_gs=True)
        assert m.residual < 1e-8
        models.append(m)
    diags = np.stack([m.diags for m in models],axis=1)
    gs = np.stack([m.gs.real for m in models])
    e = np.array([-np.linalg.eigvalsh(m.J)[0] for m in models])
    edge_mean, center = float(e.mean()),float(fields.mean())
    data = fields,diags,gs,models[0].shell,models
    bundle = dict(edge_bounds=[float(e.min()),float(e.max())],fits={})
    rng = np.random.default_rng(760600231)
    for depth in DEPTHS:
        objective = loss_function(data,{'field_center':center},depth,'layer_fidelity',np.log(edge_mean/e))
        starts = []
        for _ in range(12):
            base = rng.normal(0,.40,3+3*depth)
            base[0] = rng.uniform(.12,.64)/np.sqrt(depth)
            x = np.r_[base,-.6,np.zeros(depth),0.]
            warm = minimize(objective,x,jac=True,method='BFGS',options=dict(maxiter=12))
            starts.append((float(warm.fun),warm.x))
        fits = [minimize(objective,x,jac=True,method='BFGS',options=dict(gtol=1e-7,maxiter=400))
                for _,x in sorted(starts,key=lambda s:s[0])[:3]]
        fit = min(fits,key=lambda s:s.fun)
        bundle['fits'][str(depth)] = dict(x=fit.x[:-1].tolist(), k=float(fit.x[-1]),
            edge_mean=edge_mean,center=center,train_F=1-float(fit.fun),
            runs=[dict(loss=float(r.fun),iterations=int(r.nit),status=str(r.message)) for r in fits])
        print(f'N=6 transfer L={depth}: mean training fidelity {1-fit.fun:.8f}',flush=True)
    write_json(path,bundle)
    return bundle


def worker_init(device):
    runtime.acquire(device,activate=True)


def scan_shard(out,tasks):
    solver = None
    failures = 0
    start = time.perf_counter()
    done = 0
    for n,seed in tasks:
        save = reference_file(out,n,seed)
        if save.exists() or save.with_suffix('.failure.json').exists():
            continue
        if solver is None or solver.n!=n:
            solver = ReferenceSolver(n)
        t = time.perf_counter()
        try:
            data = solver.scan(seed,cpu.make_J(n,seed))
            data['elapsed_s'] = time.perf_counter()-t
            atomic_npz(save,**data)
        except ArithmeticError as exc:
            write_json(save.with_suffix('.failure.json'),dict(N=n,seed=seed,error=str(exc)))
            failures+=1
        done+=1
        if done%5==0 or done==len(tasks):
            print(f'Reference worker {os.getpid()} completed {done} new scans, '
                  f'{failures} unresolved, last N={n}, {time.perf_counter()-t:.2f}s',flush=True)
    runtime.free_memory_pool()
    return dict(new=done,failures=failures,elapsed_s=time.perf_counter()-start)


def set_ensemble(out,n,seeds):
    global _ensemble
    _ensemble = None
    runtime.free_memory_pool()
    circuits = Circuits(n)
    samples = []
    for seed in seeds:
        ref = load_ref(out,n,seed)
        if not bool(ref['gpu_verified']):
            raise ValueError(f'Unverified training ground state N={n}, seed={seed}')
        scale = np.linalg.norm(ref['J'])/np.sqrt(n)
        edge = -np.linalg.eigvalsh(ref['J'])[0]/scale
        compact = circuits.compact(ref)
        cached = circuits.upload(compact) if len(samples)<CACHE else None
        samples.append((scale,edge,compact,cached))
    _ensemble = circuits,samples
    return len(samples)


def shard_loss(x,depth,fit,bounds):
    circuits,samples = _ensemble
    p = 3+3*depth
    loss = 0.
    grad = np.zeros_like(x)
    for scale,edge,compact,cached in samples:
        model = circuits.bind(cached if cached is not None else circuits.upload(compact))
        log_edge = np.log(fit['edge_mean']/np.clip(edge,*bounds))
        theta,factors,slopes,field,delta = angles(x,depth,scale,model.b/scale,log_edge,fit['center'])
        value,g,_ = gradients.nov3_infidelity_grad(model,theta,depth)
        loss += value
        grad[:p] += g*factors
        grad[p] += g[0]*x[0]*delta/scale
        grad[p+1:-1] += (g[3:]*x[3:p]).reshape(depth,3).sum(axis=1)*delta
        response = x[:p]*slopes
        response[0] /= scale
        grad[-1] += (g@response)*field*log_edge
    return loss,grad,len(samples)


def release_ensemble():
    global _ensemble
    _ensemble = None
    runtime.free_memory_pool()


def distributed(pools,fn,args):
    jobs = [p.submit(fn,*a) for p,a in zip(pools,args,strict=True)]
    return [j.result() for j in jobs]


def combine(losses):
    count = sum(x[2] for x in losses)
    return sum(x[0] for x in losses)/count, sum(x[1] for x in losses)/count


def setup_ensemble(pools,out,n,seeds):
    usable = [seed for seed in seeds if reference_file(out,n,seed).exists() and
              bool(read_scalar(out,n,seed,'gpu_verified'))]
    if len(usable)!=len(seeds):
        print(f'N={n}: {len(usable)}/{len(seeds)} validated grid ground states for refit',flush=True)
    if len(usable)<2:
        raise RuntimeError(f'N={n} has too few verified refit states')
    counts = distributed(pools,set_ensemble,[(out,n,usable[i::2]) for i in range(2)])
    assert sum(counts)==len(usable)
    return usable


def read_scalar(out,n,seed,key):
    with np.load(reference_file(out,n,seed),allow_pickle=False) as f:
        return f[key].item()


def refit_size(pools,out,n,seeds,bundle,plan):
    path = out/'refits'/f'N{n}.json'
    done = json.loads(path.read_text()) if path.exists() else {}
    if len(done)==len(DEPTHS):
        return done
    usable = setup_ensemble(pools,out,n,seeds)
    bounds = bundle['edge_bounds']
    for d in DEPTHS:
        if str(d) in done:
            continue
        fit = bundle['fits'][str(d)]
        init = np.r_[fit['x'],fit['k']]
        best = (np.inf,init.copy())
        n_calls = 0
        t = time.perf_counter()

        def objective(x):
            nonlocal best,n_calls
            result = combine(distributed(pools,shard_loss,[(x,d,fit,bounds)]*2))
            if result[0] < best[0]:
                best = result[0],x.copy()
            n_calls += 1
            if n_calls%10==0:
                print(f'Refit N={n} L={d}, evaluation {n_calls}, best F={1-best[0]:.7f}',flush=True)
            return result

        opt = minimize(objective,init,jac=True,method='BFGS',
                       options=dict(maxiter=plan['fit_iterations'],gtol=plan['gtol']))
        done[str(d)] = dict(x=best[1].tolist(),training_F=1-float(best[0]),training_seeds=usable,
            iterations=int(opt.nit),evaluations=int(opt.nfev),status=str(opt.message),
            elapsed_s=time.perf_counter()-t)
        write_json(path,done)
    distributed(pools,release_ensemble,[(),()])
    return done


def score_file(out,cohort,n,seed):
    return out/'scores'/cohort/f'N{n}'/f'{seed}.npz'


def score_shard(out,cohort,n,seeds,bundle,refits=None):
    circuits = Circuits(n)
    count = 0
    for seed in seeds:
        save = score_file(out,cohort,n,seed)
        if save.exists() or not reference_file(out,n,seed).exists():
            continue
        ref = load_ref(out,n,seed)
        if not bool(ref['gpu_verified']):
            continue
        model = circuits.bind(circuits.upload(circuits.compact(ref)))
        scale = np.linalg.norm(ref['J'])/np.sqrt(n)
        edge = -np.linalg.eigvalsh(ref['J'])[0]/scale
        fidelities,energies,schedules = [],[],[]
        for d in DEPTHS:
            fit = bundle['fits'][str(d)]
            r,log_edge = covariates(ref_to_model(ref),scale,fit,bundle['edge_bounds'])
            sources = [np.r_[fit['x'],fit['k']]]
            if refits is not None:
                sources.append(np.array(refits[str(d)]['x']))
            for vec in sources:
                theta,*_ = angles(vec,d,scale,r,log_edge,fit['center'])
                energy,state = model.energy_of_params(theta,d)
                fidelity = model.fidelity(state)
                if not np.isfinite(energy) or not -1e-10<=fidelity<=1+1e-10:
                    raise ArithmeticError(f'Invalid score for N={n}, seed={seed}, depth={d}')
                fidelities.append(np.clip(fidelity,0,1))
                energies.append((energy-model.e0)/n)
                schedules.append(np.pad(theta,(0,21-len(theta)),constant_values=np.nan))
                del state
        atomic_npz(save,seed=seed,fidelities=fidelities,error_per_spin=energies,angles=schedules,
                   valid_peak=ref['valid_peak'],B=ref['B'],even_gap=ref['even_gap'],odd_gap=ref['odd_gap'],
                   s_J=scale,edge=edge)
        count+=1
        if count%25==0:
            print(f'Scored {cohort} N={n}, {count} new instances on worker {os.getpid()}',flush=True)
    del circuits
    runtime.free_memory_pool()
    return count


def ref_to_model(ref):
    from types import SimpleNamespace
    return SimpleNamespace(J=ref['J'],b=float(ref['B']))


def summarize(out,cohorts,plan,output):
    with (out/f'{output}.csv').open('w') as dst:
        w = csv.writer(dst)
        w.writerow(['N','L','assigned','scored','valid','transfer_F','refit_F','gain_pp',
                    'gain_lower95_pp','gain_upper95_pp','transfer_p10','refit_p10'])
        rng = np.random.default_rng(7606)
        for n in SIZES:
            rows = []
            scored = 0
            for cohort in cohorts:
                for seed in plan['cohorts'][str(n)][cohort]:
                    path = score_file(out,cohort,n,seed)
                    if path.exists():
                        with np.load(path,allow_pickle=False) as f:
                            scored+=1
                            if bool(f['valid_peak']):
                                rows.append(f['fidelities'].reshape(6,2))
            if not rows:
                print(f'N={n} had no valid scores in {cohorts}',flush=True)
                continue
            values = np.array(rows)
            draw = rng.integers(len(rows),size=(6000,len(rows)))
            for d in DEPTHS:
                m = values[:,d-1]
                gain = 100*(m[:,1]-m[:,0])
                lo,hi = np.quantile(gain[draw].mean(axis=1),(.025,.975))
                w.writerow([n,d,500*len(cohorts),scored,len(rows),*m.mean(axis=0),gain.mean(),lo,hi,
                            *np.quantile(m,.1,axis=0)])


def execute(out):
    out.mkdir(parents=True,exist_ok=True)
    from fcntl import flock, LOCK_EX, LOCK_NB
    lock = (out/'campaign.lock').open('a')
    flock(lock,LOCK_EX|LOCK_NB)
    plan = manifest()
    path = out/'manifest.json'
    if path.exists():
        if json.loads(path.read_text())!=json.loads(json.dumps(plan)):
            raise ValueError('Manifest changed. Resume with the original code or choose a separate output directory.')
    else:
        write_json(path,plan)
    pools=[ProcessPoolExecutor(max_workers=1,mp_context=get_context('spawn'),
                               initializer=worker_init,initargs=(d,)) for d in DEVICES]
    try:
        from production_checks import physics_check
        stage(out,'physics_checks')
        result=distributed(pools,physics_check,[(d,) for d in DEVICES])
        write_json(out/'physics_checks.json',result)
        stage(out,'train_transfer')
        bundle=train_transfer(out,plan)
        stage(out,'preflight_references')
        prelim=[(n,seed) for n in SIZES for seed in plan['cohorts'][str(n)]['A'][:10]]
        prelim.extend((24,s) for s in plan['cohorts']['24']['refit'])
        timings=distributed(pools,scan_shard,[(out,prelim[i::2]) for i in range(2)])
        stage(out,'preflight_loss_and_scoring')
        # Independent shard sum is checked on exactly the same small-system inputs.
        from production_checks import verify_sharding
        shard=verify_sharding(pools,out,bundle,plan)
        usable=setup_ensemble(pools,out,24,plan['cohorts']['24']['refit'])
        fit=bundle['fits']['6']
        x=np.r_[fit['x'],fit['k']]
        t=time.perf_counter()
        loss,grad=combine(distributed(pools,shard_loss,[(x,6,fit,bundle['edge_bounds'])]*2))
        preflight_refit_s=time.perf_counter()-t
        assert np.isfinite(loss) and np.isfinite(grad).all()
        distributed(pools,release_ensemble,[(),()])
        for n in SIZES:
            seeds = plan['cohorts'][str(n)]['A'][:10]
            distributed(pools,score_shard,[(out,'preflight',n,seeds[i::2],bundle) for i in range(2)])
        write_json(out/'preflight.json',dict(reference_timings=timings,refit_count=len(usable),
            full_N24_L6_objective_s=preflight_refit_s,sharding=shard))
        for cohort in ('A','B'):
            for n in SIZES:
                groups=plan['cohorts'][str(n)]
                tasks=[(n,seed) for key in (('refit',cohort) if cohort=='A' else (cohort,))
                       for seed in groups[key]]
                stage(out,'references',batch=cohort,N=n,assigned=len(tasks))
                distributed(pools,scan_shard,[(out,tasks[i::2]) for i in range(2)])
                stage(out,'refit',batch=cohort,N=n)
                refits=refit_size(pools,out,n,groups['refit'],bundle,plan)
                stage(out,'score',batch=cohort,N=n)
                distributed(pools,score_shard,[(out,cohort,n,groups[cohort][i::2],bundle,refits)
                                               for i in range(2)])
            summarize(out,(cohort,),plan,f'batch_{cohort}')
            stage(out,'batch_table_complete',batch=cohort,table=str(out/f'batch_{cohort}.csv'))
        summarize(out,('A','B'),plan,'pooled')
        stage(out,'complete')
    except BaseException as exc:
        stage(out,'failed',error=repr(exc))
        raise
    finally:
        for pool in pools:
            pool.shutdown(cancel_futures=True)
        lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT)
    args=parser.parse_args()
    execute(args.out.resolve())
