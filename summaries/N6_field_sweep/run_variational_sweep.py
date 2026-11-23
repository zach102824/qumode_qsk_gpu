"""N=6 field sweep matching chi_sg in arXiv:2204.02923 Fig. 2 left.

CPU-only exploratory experiment, separate from production. Reoptimizes each
field/circuit/depth with SPSA ONLY: two cold starts, inclusive Q=1024*L.
Checkpoints one JSON per instance/field. Resume requires identical settings.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from scipy.linalg import eigh
from cpu_oracle.src.hamiltonian import Model
from cpu_oracle.src.spsa import optimize,query_schedule
from qumode_qsk_gpu.io_util import save_json,sha256_json

OUT=Path(__file__).resolve().parent
N=6
FIELDS=[round(k/20,9) for k in range(1,61)]
Z=1-2*((np.arange(64)[:,None]>>np.arange(6))&1)
X=np.zeros((64,64))
for i in range(6):
    X[np.arange(64),np.arange(64)^(1<<i)]=1
EVEN=np.zeros((64,32))
for k in range(32):
    EVEN[k,k]=EVEN[63-k,k]=1/np.sqrt(2)
CONFIG=dict(N=6,fields=FIELDS,depths=[1,2],methods=['nov3','qaoa'],
            starts=2,query_budgets={'1':1024,'2':2048},optimizer='SPSA',
            backend='cpu_oracle',selection='lowest queried energy within inclusive budget',
            susceptibility='sum_ij <ZiZj>^2 / N, diagonal terms included',
            paper='https://arxiv.org/abs/2204.02923',
            exact_solver='dense even-parity eigensolve (32x32); positive-B GS',
            coupling_variance='1/N',longitudinal_field=0,
            warm_starts=False)
PHYSICS_FILES=['cpu_oracle/src/hamiltonian.py','cpu_oracle/src/kernels_numba.py',
               'cpu_oracle/src/spsa.py']
CONFIG['physics_hashes']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in PHYSICS_FILES}
CONFIG['analysis_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
CONFIG_HASH=sha256_json(CONFIG)


def metrics(psi,model,e0,gs):
    p=np.abs(psi)**2
    C=Z.T@(p[:,None]*Z)
    chi=float(np.sum(C*C)/N)
    local=p@Z
    parity=float(np.vdot(psi,psi[::-1]).real)
    energy=model.energy(psi)
    assert abs(np.vdot(psi,psi).real-1)<1e-9
    assert 1-1e-9<=chi<=N+1e-9
    assert np.max(np.abs(local))<1e-9
    assert abs(parity-1)<1e-9
    return dict(chi_sg=chi,chi_sg_per_site=chi/N,energy=energy,
                energy_error_per_spin=(energy-e0)/N,
                fidelity=float(abs(np.vdot(gs,psi))**2),
                max_abs_local_mz=float(np.max(np.abs(local))),parity=parity)


def worker(index):
    seed=831106000+index
    base=ROOT/f'runs/dual_gpu/instances/N6_seed{seed}'
    attempt=max([p for p in base.glob('attempt-*') if (p/'complete.json').exists()],key=lambda p:p.stat().st_mtime_ns)
    with np.load(next((attempt/'ref').glob('*.npz')),allow_pickle=False) as ref:
        J=ref['J'].copy()
    model=Model(N,seed,1.0,J=J,compute_gs=False)
    directory=OUT/'checkpoints'/f'seed{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    t0=time.time()
    for position,b in enumerate(FIELDS):
        target=directory/f'b_{b:.2f}.json'
        if target.exists():
            old=json.loads(target.read_text())
            if old.get('config_sha256')!=CONFIG_HASH:
                raise RuntimeError('Checkpoint settings differ: '+str(target))
            continue
        model.b=b
        H=np.diag(model.diags[0])-b*X
        ev,vec=eigh(EVEN.T@H@EVEN)
        gs=EVEN@vec[:,0]
        e0=float(ev[0])
        residual=float(np.linalg.norm(H@gs-e0*gs))
        assert residual<1e-10
        model.load_gs(gs,e0)
        exact=dict(N=N,index=index,seed=seed,b=b,L=0,method='ED',optimizer='ED',
                   **metrics(gs,model,e0,gs),residual=residual)
        selected=[]
        for L in (1,2):
            for method in ('nov3','qaoa'):
                winner=optimize(model,method,L)
                schedule=query_schedule(L)
                assert winner['calls']==1024*L
                assert all(winner['query_roles'].get(role,0)==count
                           for role,count in schedule['roles'].items())
                assert sum(winner['query_roles'].values())==1024*L
                assert len(winner['initial_points'])==2
                ledger=winner.pop('query_log')
                assert len(ledger)==winner['calls']
                winner['query_log_sha256']=sha256_json(ledger)
                winner['optimizer']='SPSA'
                psi=model.state(winner['x'],L,method)
                obs=metrics(psi,model,e0,gs)
                assert abs(obs['energy']-winner['best_E'])<1e-9
                assert obs['energy_error_per_spin']>-1e-9
                selected.append(dict(N=N,index=index,seed=seed,b=b,L=L,method=method,
                                     optimizer='SPSA',calls=winner['calls'],**obs,
                                     winner=winner))
        save_json(target,dict(config_sha256=CONFIG_HASH,exact=exact,
                              optimizer='SPSA',selected=selected))
        save_json(directory/'status.json',dict(state='running',pid=os.getpid(),
                  seed=seed,fields_completed=position+1,total_fields=len(FIELDS),
                  latest_b=b,wall_s=time.time()-t0))
    save_json(directory/'status.json',dict(state='finished',seed=seed,
              fields_completed=len(FIELDS),total_fields=len(FIELDS),wall_s=time.time()-t0))
    return dict(seed=seed,fields=len(FIELDS),wall_s=time.time()-t0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--instances',type=int,default=30)
    args=ap.parse_args()
    if not 1<=args.instances<=30 or not 1<=args.workers<=16:
        ap.error('instances in 1..30 and workers in 1..16')
    from qumode_qsk_gpu.dual import lock
    with lock(OUT/'sweep.lock'):
        save_json(OUT/'config.json',dict(CONFIG,config_sha256=CONFIG_HASH,instances=args.instances))
        completed=[]
        started=time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(worker,i):i for i in range(args.instances)}
            save_json(OUT/'status.json',dict(state='running',pid=os.getpid(),workers=args.workers,
                      target_instances=args.instances,completed_instances=completed,
                      fields_per_instance=60,started_unix=started))
            try:
                for future in as_completed(futures):
                    result=future.result()
                    completed.append(result)
                    print('completed',json.dumps(result),flush=True)
                    save_json(OUT/'status.json',dict(state='running',pid=os.getpid(),workers=args.workers,
                              target_instances=args.instances,completed_instances=completed,
                              fields_per_instance=60,started_unix=started,wall_s=time.time()-started))
            except BaseException as exc:
                save_json(OUT/'status.json',dict(state='failed',error=repr(exc),
                          completed_instances=completed,wall_s=time.time()-started))
                raise
        save_json(OUT/'status.json',dict(state='finished',target_instances=args.instances,
                  completed_instances=completed,wall_s=time.time()-started))
        print('Sweep finished',time.time()-started,flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
