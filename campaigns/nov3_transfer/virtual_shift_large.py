"""Paired transfer check of frozen N=6 virtual-shift mixers on archived cohorts."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from field_star import OUT, star
from fixed_pulse_profile import linked_cubic
from production import (DEFAULT, Circuits, covariates, load_ref, np, ref_to_model,
                        runtime, worker_init)
from qumode_qsk_gpu.kernels import walsh_inplace


def evaluate(n):
    fits = json.loads((OUT/'virtual_shift_mixer_fits.json').read_text())
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    with np.load(OUT/f'learned_cost_N{n}.npz') as archive:
        seeds = archive['seeds']
        baseline = archive['scores'][:,[archive['names'].tolist().index(f'L{d}_fixed') for d in (1,2,3)]]
    if n == 12:
        seeds = seeds[:5]
    xp = runtime.xp()
    circ = Circuits(n)
    index = xp.arange(1<<n,dtype=xp.int32)
    weight = circ.model.shell[:,0]
    rows = []
    for i,seed in enumerate(seeds):
        ref = load_ref(DEFAULT,n,int(seed))
        j = ref['J']
        scale = np.linalg.norm(j)/np.sqrt(n)
        k = j@j
        np.fill_diagonal(k,0.)
        k *= np.linalg.norm(j)/np.linalg.norm(k)
        half = xp.stack([circ.solver.diagonal_for(m) for m in (j,k,linked_cubic(j),j*j)])
        diag = xp.concatenate((half,half[:,::-1]),axis=1)
        generators = xp.concatenate((diag[:3],xp.asarray(star(j)[0])[None,:]),axis=0)
        local = xp.zeros_like(weight,dtype=xp.float64)
        strengths = (j*j).sum(axis=1)
        for spin, strength in enumerate(strengths):
            local += (strength/scale**2)*((index>>spin)&1)
        exchange = (strengths.sum()/2-diag[3])/(2*scale**2)
        shell = xp.stack((weight,local-weight,local-exchange))
        hgs = xp.asarray(ref['gs_even'])
        gs = xp.concatenate((hgs,hgs[::-1]))/np.sqrt(2.)
        for d in (1,2,3):
            rule = bundle['fits'][str(d)]
            r,edge = covariates(ref_to_model(ref),scale,rule,bundle['edge_bounds'])
            x = np.array(fits[str(d)]['x'])
            delta = r*np.exp(x[-1]*edge)-rule['center']
            phase = xp.exp((-1j*(1+x[4+3*d]*delta)/scale)*(xp.asarray(x[:4])@generators))
            state = circ.model.plus.copy()[None,:]
            for ell,beta in enumerate(x[4:4+3*d].reshape(d,3)):
                state *= phase
                state = walsh_inplace(state,n)
                state *= xp.exp((-1j*(1+x[5+3*d+ell]*delta))*(xp.asarray(beta)@shell))
                state = walsh_inplace(state,n)
            fidelity = float(abs(state[0]@gs)**2)
            if i==0:
                np.testing.assert_allclose(float(xp.linalg.norm(state)),1.,atol=1e-10,rtol=0)
            rows.append((n,int(seed),d,fidelity,baseline[i,d-1]))
    if n==12:
        with (OUT/'virtual_shift_mixer_cases.csv').open() as f:
            saved = {(int(v['seed']),int(v['depth'])):float(v['virtual_F']) for v in csv.DictReader(f)}
        for _,seed,d,score,_ in rows:
            np.testing.assert_allclose(score,saved[seed,d],atol=1e-9,rtol=0)
    print('Verified',n,len(seeds),flush=True)
    return rows


if __name__=='__main__':
    with (ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,initargs=(0,)) as a,
          ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,initargs=(1,)) as b):
        a.submit(evaluate,12).result()
        tasks = [a.submit(evaluate,18),b.submit(evaluate,24),a.submit(evaluate,21)]
        rows = sorted(row for task in tasks for row in task.result())
    with (OUT/'virtual_shift_large_cases.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['N','seed','depth','virtual_F','triples_F'])
        w.writerows(rows)
    with (OUT/'virtual_shift_large_summary.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['N','depth','count','virtual_F_pct','triples_F_pct','gain_pp','lo95','hi95'])
        for n in (18,21,24):
            for d in (1,2,3):
                scores = 100*np.array([r[3:] for r in rows if r[0]==n and r[2]==d])
                diff = scores[:,0]-scores[:,1]
                draws = np.random.default_rng(6814+n+d).integers(len(scores),size=(4000,len(scores)))
                w.writerow([n,d,len(scores),*scores.mean(0),diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])])
