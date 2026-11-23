"""Measure energy on the frozen states from the paired fixed-cost fidelity sweep."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from compare_fixed_qaoa import FITS, QAOA, VARIANTS
from field_star import OUT, star, templates
from fixed_pulse_profile import linked_cubic
from layer_cost_structure import PROFILE, SAMPLES
from production import (DEFAULT, Circuits, angles, atomic_npz, covariates, load_ref,
                        np, ref_to_model, runtime, worker_init)
from qumode_qsk_gpu.kernels import energy, walsh_inplace


def fixed_rules():
    profiles = json.loads(PROFILE.read_text())
    raw = json.loads((OUT/'fits.json').read_text())['fits']
    depth45 = json.loads(FITS.read_text())
    rules = []
    for d in range(1,7):
        if d==6:
            x = np.asarray(raw[str(d)]['star']['x'])
        elif d in (4,5):
            x = np.asarray(depth45[str(d)][VARIANTS[0]]['x'])
        else:
            p = profiles[str(d)]['fixed']
            q = np.array(p['q'][0])
            x = np.r_[q[0],0.,0.,p['controls'],q[1:]/q[0]]
        rules.append(x)

    return rules


def score(n):
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    rules = fixed_rules()
    with (np.load(OUT/f'learned_cost_N{n}.npz') as linked,
          np.load(OUT/f'depth45_N{n}.npz') as extra,
          np.load(OUT/f'raw_cost_N{n}.npz') as raw6):
        seeds = linked['seeds']
        np.testing.assert_array_equal(seeds,extra['seeds'])
        np.testing.assert_array_equal(seeds,raw6['seeds'])
        expected = np.column_stack((
            *(linked['scores'][:,linked['names'].tolist().index(f'L{d}_fixed')] for d in (1,2,3)),
            extra['scores'][:,:,0], raw6['scores'][:,raw6['names'].tolist().index('L6_fixed')]))

    circ = Circuits(n)
    xp = runtime.xp()
    errors = np.empty((len(seeds),6,2))
    qdir = QAOA/'transfer_energy'/'scores'/f'N{n}'
    for i,seed in enumerate(seeds):
        ref = load_ref(DEFAULT,n,int(seed))
        j = ref['J']
        field, e0 = float(ref['B']), float(ref['E0'])
        scale = np.linalg.norm(j)/np.sqrt(n)
        k2, raw3 = templates(j)[:2]
        half = xp.stack([circ.solver.diagonal_for(m) for m in (j,k2,linked_cubic(j),raw3)])
        diag = xp.concatenate((half,half[:,::-1]),axis=1)
        quartet = xp.asarray(star(j)[0])
        hgs = xp.asarray(ref['gs_even'])
        gs = xp.concatenate((hgs,hgs[::-1]))/np.sqrt(2.)
        with np.load(qdir/f'{seed}.npz') as qdata:
            errors[i,:,1] = qdata['errors'][:,1]
        for d,x in enumerate(rules,1):
            rule = bundle['fits'][str(d)]
            r,edge = covariates(ref_to_model(ref),scale,rule,bundle['edge_bounds'])
            theta = angles(x[:-3],d,scale,r,edge,rule['center'])[0]
            generator = diag[0]+x[-3]*diag[1]+x[-2]*diag[3 if d==6 else 2]+x[-1]*quartet
            phase = xp.exp(-1j*theta[0]*generator)
            state = circ.model.plus.copy()[None,:]
            for beta in theta[3:].reshape(d,3):
                state *= phase
                state = walsh_inplace(state,n)
                state *= xp.exp(-1j*(xp.asarray(beta)@circ.model.shell.T))
                state = walsh_inplace(state,n)
            np.testing.assert_allclose(float(abs(state[0]@gs)**2),expected[i,d-1],atol=2e-8,rtol=0.)
            total, _ = energy(state,diag[0],field,n)
            errors[i,d-1,0] = float(total[0])-e0
    if n in (12,15):
        with np.load(OUT/f'N{n}.npz') as old:
            np.testing.assert_array_equal(seeds,old['seeds'])
            target = old['scores'][:,old['depths'].tolist().index(6),old['methods'].tolist().index('star'),1]
            np.testing.assert_allclose(errors[:,5,0],target,atol=1e-8,rtol=0.)
    assert np.isfinite(errors).all() and errors.min()>=-1e-8
    atomic_npz(OUT/f'fixed_qaoa_energy_N{n}.npz',seeds=seeds,errors=errors)
    print('Verified energy and state fidelity',n,len(seeds),flush=True)


def summarize():
    path = OUT/'fixed_vs_qaoa_energy.csv'
    with path.open('w',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['N','L','cases','fixed_total_error','qaoa_total_error',
                    'fixed_error_per_spin','qaoa_error_per_spin','qaoa_minus_fixed_per_spin',
                    'paired_lo95_per_spin','paired_hi95_per_spin'])
        for n in SAMPLES:
            with np.load(OUT/f'fixed_qaoa_energy_N{n}.npz') as a:
                errors = a['errors']
            draws = np.random.default_rng(873242+n).integers(len(errors),size=(4000,len(errors)))
            for i in range(6):
                means = errors[:,i].mean(0)
                diff = (errors[:,i,1]-errors[:,i,0])/n
                bounds = np.quantile(diff[draws].mean(1),[.025,.975])
                w.writerow([n,i+1,len(errors),*means,*(means/n),diff.mean(),*bounds])


def target_trained_n15():
    from production_reference import ReferenceSolver
    from qaoa_matched import EvenQAOA, angles as qaoa_angles, prepare_sample

    worker_init(1)
    n = 15
    solver = ReferenceSolver(n)
    xp = runtime.xp()
    sim = EvenQAOA(n,xp)
    config = json.loads((QAOA/'config.json').read_text())
    fits = json.loads((QAOA/'fits_N15.json').read_text())
    with np.load(OUT/'learned_cost_N15.npz') as a:
        seeds = a['seeds']
    errors = np.empty((len(seeds),2,2))
    for i,seed in enumerate(seeds):
        ref = load_ref(DEFAULT,n,int(seed))
        diag,ground,cov = prepare_sample(solver,ref,config)
        with np.load(QAOA/'scores'/'N15'/f'{seed}.npz') as a:
            expected = a['fidelity'][4:6,1:]
        for d in (5,6):
            theta = np.stack([qaoa_angles(np.asarray(fits[k][str(d)]['x']),d,*cov,config['center'])[0]
                              for k in ('fresh','warm')])
            fidelity,total = sim.evaluate(theta,diag,ground,False,transverse_field=float(ref['B']))
            np.testing.assert_allclose(xp.asnumpy(fidelity),expected[d-5],atol=1e-9)
            errors[i,d-5] = xp.asnumpy(total)-float(ref['E0'])
    assert np.isfinite(errors).all() and errors.min()>=-1e-8
    atomic_npz(OUT/'fixed_qaoa_target_energy_N15.npz',seeds=seeds,errors=errors)


def main():
    if sys.argv[1:]==['target15']:
        target_trained_n15()
        return
    ctx = get_context('spawn')
    with (ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(0,)) as a,
          ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(1,)) as b):
        tasks = [(a,b)[i%2].submit(score,n) for i,n in enumerate((24,15,21,12,18,9,6))]
        for task in tasks:
            task.result()
    summarize()


if __name__=='__main__':
    main()
