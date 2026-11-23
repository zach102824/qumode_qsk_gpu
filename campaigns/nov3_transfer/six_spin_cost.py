"""Test a connected six-spin cost template with one additional shared weight."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from multiprocessing import get_context

from field_star import OUT, objective, star, templates, training_data, walsh
from fixed_pulse_profile import linked_cubic, optimize
from fixed_qaoa_energy import fixed_rules
from production import (DEFAULT, angles, covariates, cpu, load_ref, np, ref_to_model,
                        worker_init, write_json)

DEPTHS = (1,3,5,6)
SIZES = (12,15)
VARIANTS = ('four_spin','six_spin')


@lru_cache(None)
def subsets(n):
    groups = np.asarray(list(combinations(range(n),6)))
    return groups,(1<<groups).sum(axis=1)


def six_weights(j):
    groups,masks = subsets(len(j))
    weights = np.zeros(len(groups))
    for c in range(6):
        weights += 3*np.prod(j[groups[:,c,None],np.delete(groups,c,axis=1)],axis=1)
    for a,b in combinations(range(6),2):
        leaves = [i for i in range(6) if i not in (a,b)]
        bond = j[groups[:,a],groups[:,b]]
        for first in combinations(leaves,2):
            second = sorted(set(leaves).difference(first))
            weights += (bond*j[groups[:,a,None],groups[:,first]].prod(axis=1)
                        *j[groups[:,b,None],groups[:,second]].prod(axis=1))
    return masks,weights


def six_diagonal(j):
    masks,weights = six_weights(j)
    values = np.zeros(1<<len(j))
    norm = np.linalg.norm(weights)
    if norm:
        values[masks] = weights*(np.linalg.norm(j[np.triu_indices(len(j),1)])/norm)
    return walsh(values)


def train_depth(d):
    plan = json.loads((DEFAULT/'manifest.json').read_text())
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    models,powers = training_data(plan)
    initial = fixed_rules()[d-1]
    features = np.stack([(
        power[0], power[1] if d==6 else cpu._zz_diag(linked_cubic(m.J),6),
        star(m.J)[0],six_diagonal(m.J)) for m,power in zip(models,powers)])
    base = objective(d,features[:,:3],models,bundle)
    extra = objective(d,features,models,bundle)
    np.testing.assert_allclose(extra(np.r_[initial,0.])[0],base(initial)[0],atol=1e-12)
    rng = np.random.default_rng(67190+d)
    direction = rng.normal(size=len(initial)+1)
    point = np.r_[initial,.09]
    np.testing.assert_allclose(extra(point)[1]@direction,
        (extra(point+1e-6*direction)[0]-extra(point-1e-6*direction)[0])/2e-6,atol=5e-7)
    old_starts = [initial,initial+.035*rng.standard_normal(len(initial)),
                  initial+.10*rng.standard_normal(len(initial))]
    new_starts = [np.r_[x,c] for x,c in zip(old_starts,(0.,.05,-.05))]
    fits = {}
    for name,loss,starts in zip(VARIANTS,(base,extra),(old_starts,new_starts)):
        x = min((optimize(loss,x) for x in starts),key=lambda x:loss(x)[0])
        fits[name] = dict(x=x.tolist(),training_F=float(1-loss(x)[0]))
    print(d,[(k,v['training_F']) for k,v in fits.items()],flush=True)
    return str(d),fits


def score(n,seeds,fits,bundle,saved):
    shell = cpu._shell_ops(n,np.arange(n).reshape(3,-1).T)
    archived = fixed_rules()
    params = {d:{'archived':archived[d-1],**{name:np.array(fits[str(d)][name]['x'])
                    for name in VARIANTS}} for d in DEPTHS}
    rows = []
    for seed in seeds:
        ref = load_ref(DEFAULT,n,int(seed))
        j,half = ref['J'],ref['gs_even']
        gs = np.r_[half,half[::-1]]/np.sqrt(2.)
        scale = np.linalg.norm(j)/np.sqrt(n)
        k2,raw = templates(j)[:2]
        diag,second,linked,cubic = [cpu._zz_diag(k,n) for k in (j,k2,linked_cubic(j),raw)]
        quartet,sextet = star(j)[0],six_diagonal(j)
        for d in DEPTHS:
            rule = bundle['fits'][str(d)]
            r,edge = covariates(ref_to_model(ref),scale,rule,bundle['edge_bounds'])
            scores = []
            for name,x in params[d].items():
                count = 4 if name=='six_spin' else 3
                theta = angles(x[:-count],d,scale,r,edge,rule['center'])[0]
                a2,a3,a4 = x[len(x)-count:len(x)-count+3]
                gen = diag+a2*second+a3*(cubic if d==6 else linked)+a4*quartet
                if count==4:
                    gen += x[-1]*sextet
                phase = np.exp(-1j*theta[0]*gen)
                state = np.full(1<<n,2**(-n/2),complex)
                for beta in theta[3:].reshape(d,3):
                    state *= phase
                    cpu.walsh_inplace_c(state,n)
                    state *= np.exp(-1j*(shell@beta))
                    cpu.walsh_inplace_c(state,n)
                scores.append(float(abs(state@gs)**2))
            np.testing.assert_allclose(scores[0],saved[int(seed)][d],atol=2e-8,rtol=0)
            rows.append([n,int(seed),d,*scores])
    return rows


def score_even_gpu(n,seeds,fits,bundle,saved):
    from expressivity import FixedCost
    from production_reference import ReferenceSolver
    from qaoa_matched import EvenQAOA

    solver = ReferenceSolver(n)
    xp = solver.xp
    sim = EvenQAOA(n,xp)
    mixer = FixedCost(sim,n)
    archived = fixed_rules()
    rows = []
    for seed in seeds:
        ref = load_ref(DEFAULT,n,int(seed))
        j,half = ref['J'],ref['gs_even']
        scale = np.linalg.norm(j)/np.sqrt(n)
        strength = np.linalg.norm(j[np.triu_indices(n,1)])
        k2,raw = templates(j)[:2]
        diag,second,linked,cubic = [solver.diagonal_for(k/scale) for k in (j,k2,linked_cubic(j),raw)]
        quartet = xp.asarray(star(j)[0][:sim.dim]/scale)
        masks,weights = six_weights(j)
        reduced = np.zeros(sim.dim)
        np.add.at(reduced,masks&(sim.dim-1),weights)
        reduced *= strength*np.sqrt(sim.dim)/(scale*np.linalg.norm(weights))
        cpu.walsh_inplace_c(reduced,n-1)
        sextet = xp.asarray(reduced)
        gs = xp.asarray(half)
        for d in DEPTHS:
            rule = bundle['fits'][str(d)]
            r,edge = covariates(ref_to_model(ref),scale,rule,bundle['edge_bounds'])
            blocks = (diag,second,cubic if d==6 else linked,quartet)
            scores = []
            for name in ('archived',*VARIANTS):
                x = archived[d-1] if name=='archived' else np.array(fits[str(d)][name]['x'])
                count = 4 if name=='six_spin' else 3
                theta = angles(x[:-count],d,scale,r,edge,rule['center'])[0]
                terms = (*blocks,sextet) if count==4 else blocks
                params = np.r_[theta[0]*scale*np.r_[1.,x[-count:]],theta[3:]]
                scores.append(1-mixer.evaluate(params,xp.stack(terms),gs,False))
            np.testing.assert_allclose(scores[0],saved[int(seed)][d],atol=2e-8,rtol=0)
            rows.append([n,int(seed),d,*scores])
        print('Scored',n,int(seed),flush=True)
    return rows


def reference_fidelities(n):
    with (np.load(OUT/f'learned_cost_N{n}.npz') as linked,
          np.load(OUT/f'depth45_N{n}.npz') as middle,
          np.load(OUT/f'raw_cost_N{n}.npz') as raw):
        seeds = linked['seeds']
        np.testing.assert_array_equal(seeds,middle['seeds'])
        np.testing.assert_array_equal(seeds,raw['seeds'])
        ref = {int(seed):{1:linked['scores'][i,linked['names'].tolist().index('L1_fixed')],
                         3:linked['scores'][i,linked['names'].tolist().index('L3_fixed')],
                         5:middle['scores'][i,1,0],
                         6:raw['scores'][i,raw['names'].tolist().index('L6_fixed')]}
               for i,seed in enumerate(seeds)}
    return seeds,ref


def publish(rows,sizes,stem):
    with (OUT/f'{stem}_cases.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['N','seed','L','archived_F','four_spin_F','six_spin_F'])
        w.writerows(rows)
    with (OUT/f'{stem}_summary.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['N','L','cases','archived_F_pct','four_spin_F_pct','six_spin_F_pct',
                    'six_minus_four_pp','lo95','hi95'])
        for n in sizes:
            for d in DEPTHS:
                values = 100*np.array([r[3:] for r in rows if r[0]==n and r[2]==d])
                draws = np.random.default_rng(n*10+d).integers(len(values),size=(5000,len(values)))
                delta = values[:,2]-values[:,1]
                w.writerow([n,d,len(values),*values.mean(0),delta.mean(),
                            *np.quantile(delta[draws].mean(1),[.025,.975])])


def large():
    ctx = get_context('spawn')
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    fits = json.loads((OUT/'six_spin_fits.json').read_text())
    seeds12,ref12 = reference_fidelities(12)
    seeds,ref = reference_fidelities(24)
    with (ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(0,)) as first,
          ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(1,)) as second):
        check = first.submit(score_even_gpu,12,seeds12[:2],fits,bundle,ref12).result()
        expected = score(12,seeds12[:2],fits,bundle,ref12)
        np.testing.assert_allclose(np.asarray(check)[:,3:],np.asarray(expected)[:,3:],atol=1e-9,rtol=0)
        tasks = [pool.submit(score_even_gpu,24,seeds[i::2],fits,bundle,ref)
                 for i,pool in enumerate((first,second))]
        rows = sorted(row for job in tasks for row in job.result())
    publish(rows,(24,),'six_spin_N24')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n24',action='store_true',help='Score archived N=24 cases using frozen fits')
    if parser.parse_args().n24:
        large()
        return
    ctx = get_context('spawn')
    with ProcessPoolExecutor(4,mp_context=ctx) as pool:
        fits = dict(pool.map(train_depth,DEPTHS))
        write_json(OUT/'six_spin_fits.json',fits)
        bundle = json.loads((DEFAULT/'transfer.json').read_text())
        jobs = []
        for n in SIZES:
            seeds,ref = reference_fidelities(n)
            jobs.extend(pool.submit(score,n,part,fits,bundle,ref) for part in np.array_split(seeds,8))
        rows = sorted(row for job in jobs for row in job.result())
    publish(rows,SIZES,'six_spin')


if __name__=='__main__':
    main()
