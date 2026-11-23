"""Measure energies of the archived per-instance fidelity BFGS winners."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from expressivity import DEPTHS, DRAW, FixedCost, OUTPUT
from field_star import star, templates
from fixed_pulse_profile import linked_cubic
from production import DEFAULT, load_ref, np, worker_init
from production_reference import ReferenceSolver
from qaoa_matched import EvenQAOA


def score(n,seeds,folder):
    physical = ReferenceSolver(n)
    xp = physical.xp
    qaoa = EvenQAOA(n,xp)
    fixed = FixedCost(qaoa,n)
    rows = []
    for seed in seeds:
        ref = load_ref(DEFAULT,n,seed)
        j,b,e0 = ref['J'],float(ref['B']),float(ref['E0'])
        s = np.linalg.norm(j)/np.sqrt(n)
        k2,raw = templates(j)[:2]
        diag = physical.diagonal_for(j)
        second = physical.diagonal_for(k2/s)
        star_diag = xp.asarray(star(j)[0][:qaoa.dim]/s)
        gs = xp.asarray(ref['gs_even'])
        generators = {name:xp.stack((diag/s,second,physical.diagonal_for(cubic/s),star_diag))
                      for name,cubic in [('linked',linked_cubic(j)),('raw',raw)]}
        result = json.loads((folder/f'N{n}_{seed}.json').read_text())
        for d in DEPTHS:
            f,q = (result[str(d)][m]['best'] for m in ('fixed','qaoa'))
            fixed_loss,f_energy = fixed.evaluate(np.array(f['x']),generators['raw' if d==6 else 'linked'],
                                                  gs,False,field=b,physical_diag=diag)
            theta = np.array(q['x'])
            theta[::2] /= s
            q_overlap,q_energy = qaoa.evaluate(theta[None,:],diag,gs,False,transverse_field=b)
            np.testing.assert_allclose([1-fixed_loss,float(q_overlap[0])],
                                       [f['F'],q['F']],atol=1e-8,rtol=0.)
            errors = [f_energy-e0,float(q_energy[0])-e0]
            assert np.isfinite(errors).all() and min(errors)>=-1e-8
            rows.append([n,seed,d,f['F'],q['F'],*errors])
    return rows


def main():
    sets = []
    for folder in (OUTPUT,OUTPUT/'large'):
        samples = json.loads((folder/'design.json').read_text())['samples']
        sets.extend((int(n),seeds,folder) for n,seeds in samples.items())
    ctx = get_context('spawn')
    with (ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(0,)) as a,
          ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(1,)) as b):
        jobs = [(a,b)[i%2].submit(score,n,seeds,folder) for i,(n,seeds,folder) in enumerate(sets)]
        rows = sorted(row for job in jobs for row in job.result())
    with (OUTPUT/'fidelity_energy_cases.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['N','seed','L','fixed_F','qaoa_F','fixed_total_error','qaoa_total_error'])
        writer.writerows(rows)
    with (OUTPUT/'fidelity_energy_summary.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['N','L','cases','fixed_F_pct','qaoa_F_pct','fixed_total_error','qaoa_total_error',
                         'fixed_error_per_spin','qaoa_error_per_spin','qaoa_minus_fixed_error_per_spin',
                         'lo95_per_spin','hi95_per_spin'])
        for n,seeds,_ in sets:
            draws = np.random.default_rng(DRAW+n).integers(len(seeds),size=(10000,len(seeds)))
            for d in DEPTHS:
                subset = np.array([r[3:] for r in rows if r[0]==n and r[2]==d])
                assert len(subset)==len(seeds)
                fidelity = 100*subset[:,:2].mean(0)
                errors = subset[:,2:]
                diff = (errors[:,1]-errors[:,0])/n
                avg = errors.mean(0)
                writer.writerow([n,d,len(seeds),*fidelity,*avg,*(avg/n),diff.mean(),
                                 *np.quantile(diff[draws].mean(1),[.025,.975])])


if __name__=='__main__':
    main()
