"""Six-spin training and paired tests of field-aware pair costs and four-spin stars."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from multiprocessing import get_context

from polynomial_cost import (OUT as POLY, DEPTHS, objective, templates, training_data)
from production import (DEFAULT, Circuits, angles, covariates, distributed, minimize, np,
                        load_ref, ref_to_model, runtime, worker_init, write_json)
from qaoa_matched import valid_cases

OUT = DEFAULT.parent / 'nov3_field_star'
VARIANTS = {'cubic': (0,1), 'field': (0,1,2), 'taper': (3,1,4),
            'star': (0,1,5), 'both': (0,1,2,5)}


@lru_cache(None)
def quartets(n):
    groups = np.array(list(combinations(range(n), 4)))
    return groups, (1 << groups).sum(axis=1)


def walsh(values):
    v = np.asarray(values).copy()
    width = 1
    while width < len(v):
        pairs = v.reshape(-1,2,width)
        left, right = pairs[:,0].copy(), pairs[:,1].copy()
        pairs[:,0], pairs[:,1] = left + right, left - right
        width *= 2
    return v


def star_coefficients(j):
    groups, masks = quartets(len(j))
    coeff = np.zeros(len(groups))
    for c in range(4):
        center = groups[:,c]
        leaves = np.delete(groups,c,axis=1)
        coeff += j[center[:,None],leaves].prod(axis=1)
    coeff *= np.linalg.norm(j[np.triu_indices(len(j),1)]) / np.linalg.norm(coeff)
    return masks, coeff


def star(j):
    masks, coeff = star_coefficients(j)
    weights = np.zeros(1 << len(j))
    weights[masks] = coeff
    return walsh(weights), coeff


def field_factor(j,b):
    square = j @ j
    np.fill_diagonal(square,0.)
    strength = np.linalg.norm(square)
    return strength / (strength + b*np.linalg.norm(j))


def basis(k,cubic,t,center,star_diag):
    return [k,cubic,(t-center)*k,t*k/center,t*(t-center)*k/center,star_diag]


def diagnose(models,extras,stars):
    groups, masks = quartets(6)
    i,j = np.triu_indices(6,1)
    pairs = (1 << i) + (1 << j)
    rows=[]
    for model,powers,(_,star_coeff) in zip(models,extras,stars):
        gs = model.gs.real * np.sign(model.gs.real.sum())
        assert gs.min()>0
        log = walsh(np.log(gs))/64
        mass = np.sum(log[1:]**2)
        pair, four = log[pairs], log[masks]
        def captured(columns, target):
            a=np.column_stack(columns)
            fitted=a@np.linalg.lstsq(a,target,rcond=None)[0]
            return 1-np.sum((target-fitted)**2)/np.sum(target**2)
        columns=[model.J[i,j],*(walsh(term)[pairs]/64 for term in powers[:2])]
        rows.append([model.seed,model.b,np.sum(pair**2)/mass,np.sum(four**2)/mass,
                     log[63]**2/mass,captured(columns[:1],pair),captured(columns[:2],pair),
                     captured(columns,pair),captured([star_coeff],four)])
    with (OUT/'log_structure.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','field','pair_share','four_share','six_share','J_pair_capture',
                    'JK2_pair_capture','cubic_pair_capture','star_four_capture'])
        w.writerows(rows)


def train(plan,bundle):
    models,extras=training_data(plan)
    stars=[star(m.J) for m in models]
    diagnose(models,extras,stars)
    fields=[field_factor(m.J,m.b) for m in models]
    center=float(np.mean(fields))
    features=np.stack([basis(e[0],e[1],t,center,s[0]) for e,t,s in zip(extras,fields,stars)])
    previous=json.loads((POLY/'fits.json').read_text())
    fits={}
    for d in DEPTHS:
        layer={}
        for name,ids in VARIANTS.items():
            old=previous[str(d)]['raw3']
            if name=='cubic':
                layer[name]=old
                continue
            parent=layer['field'] if name=='both' else old
            x0=np.r_[parent['x'],0.]
            obj=objective(d,features[:,ids,:],models,bundle)
            rng=np.random.default_rng(991+d)
            direction=rng.normal(size=len(x0))
            diff=(obj(x0+1e-6*direction)[0]-obj(x0-1e-6*direction)[0])/2e-6
            np.testing.assert_allclose(diff,obj(x0)[1]@direction,atol=3e-7)
            starts=[x0,x0+.035*rng.normal(size=len(x0)),x0+.09*rng.normal(size=len(x0))]
            runs=[minimize(obj,x,jac=True,method='BFGS',options={'maxiter':400,'gtol':1e-7}) for x in starts]
            best=min(runs,key=lambda r:r.fun)
            x=best.x if best.fun<obj(x0)[0] else x0
            layer[name]=dict(x=x.tolist(),train_F=1-obj(x)[0],status=str(best.message))
        fits[str(d)]=layer
        print('fit depth',d,flush=True)
    write_json(OUT/'fits.json',dict(center=center,fits=fits))
    return center,fits


def score(n,cases,bundle,center,fits):
    circ=Circuits(n)
    xp=runtime.xp()
    scores=[]
    for _,seed in cases:
        ref=load_ref(DEFAULT,n,seed)
        model=circ.bind(circ.upload(circ.compact(ref)))
        j=ref['J']
        scale=np.linalg.norm(j)/np.sqrt(n)
        diag,k,unused=model.diags
        odd=circ.solver.diagonal_for(templates(j)[1])
        cubic=xp.concatenate((odd,odd[::-1]))
        features=basis(k,cubic,field_factor(j,float(ref['B'])),center,xp.asarray(star(j)[0]))
        with np.load(POLY/'scores'/f'N{n}'/f'{seed}.npz') as old:
            baseline=old['scores'][:,2,:]
        layers=[]
        for index,d in enumerate(DEPTHS):
            src=bundle['fits'][str(d)]
            r,edge=covariates(ref_to_model(ref),scale,src,bundle['edge_bounds'])
            values=[]
            for name,ids in VARIANTS.items():
                x=np.array(fits[str(d)][name]['x'])
                theta=angles(x[:-len(ids)],d,scale,r,edge,src['center'])[0]
                theta[1:3]=[1.,0.]
                model.diags=[diag,sum(a*features[i] for a,i in zip(x[-len(ids):],ids)),unused]
                energy,psi=model.energy_of_params(theta,d)
                values.append([model.fidelity(psi),energy-model.e0])
            np.testing.assert_allclose(values[0],baseline[index],atol=1e-9)
            layers.append(values)
        scores.append(layers)
    runtime.free_memory_pool()
    return np.asarray(scores)


def main():
    OUT.mkdir(exist_ok=True)
    plan=json.loads((DEFAULT/'manifest.json').read_text())
    for n,seeds in json.loads((DEFAULT/'top_up_seeds.json').read_text()).items():
        plan['cohorts'][n]['top_up']=seeds
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    center,fits=train(plan,bundle)
    rows=[]
    with (ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,initargs=(0,)) as a,
          ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,initargs=(1,)) as b):
        for n in (12,15):
            cases=valid_cases(DEFAULT,n,plan)
            shards=distributed((a,b),score,[(n,cases[i::2],bundle,center,fits) for i in range(2)])
            values=np.stack(shards,axis=1).reshape(len(cases),len(DEPTHS),len(VARIANTS),2)
            assert np.isfinite(values).all() and values[...,1].min()>-1e-8
            np.savez(OUT/f'N{n}.npz',scores=values,seeds=[s for _,s in cases],methods=list(VARIANTS),depths=DEPTHS)
            draws=np.random.default_rng(109+n).integers(len(cases),size=(4000,len(cases)))
            for di,d in enumerate(DEPTHS):
                for vi,name in enumerate(VARIANTS):
                    f=100*values[:,di,vi,0]
                    g=f-100*values[:,di,0,0]
                    rows.append([n,d,name,len(f),f.mean(),values[:,di,vi,1].mean(),g.mean(),
                                 *np.quantile(g[draws].mean(axis=1),[.025,.975])])
            with (OUT/'summary.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['N','L','variant','cases','mean_F_pct','mean_abs_energy_error','gain_pp','lo95','hi95'])
                w.writerows(rows)
            print('scored',n,flush=True)


if __name__=='__main__':
    main()
