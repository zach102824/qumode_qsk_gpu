"""Finish the fixed-cost depth sweep and pair it with archived QAOA scores."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from field_star import OUT, objective, star, templates, training_data
from fixed_pulse_profile import linked_cubic, optimize
from layer_cost_structure import SAMPLES, PROFILE, test_seeds
from production import (DEFAULT, Circuits, angles, atomic_npz, covariates, cpu,
                        load_ref, np, ref_to_model, runtime, worker_init, write_json)
from qumode_qsk_gpu.kernels import walsh_inplace

FITS = OUT/'depth45_fits.json'
QAOA = OUT.parent/'qaoa_matched_transfer'
VARIANTS = ('linked','raw')


def fit_depth(depth):
    plan = json.loads((DEFAULT/'manifest.json').read_text())
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    profiles = json.loads(PROFILE.read_text())
    raw = json.loads((OUT/'fits.json').read_text())['fits']
    models, powers = training_data(plan)
    stars = [star(m.J)[0] for m in models]
    linked = [cpu._zz_diag(linked_cubic(m.J),6) for m in models]
    src = bundle['fits'][str(depth)]
    theta = np.asarray(src['x'])
    originals = np.r_[theta[0],0.,0.,theta[3:],src['k'],theta[1],0.,0.]
    rng = np.random.default_rng(57001+depth)
    out = {}
    for name, cubes in zip(VARIANTS,(linked,powers[:,1])):
        features = np.stack((powers[:,0],cubes,stars),axis=1)
        loss = objective(depth,features,models,bundle)
        starts = [originals.copy()]
        for near in (3,6):
            if name=='linked':
                fit = profiles[str(near)]['fixed']
                generator = np.array(fit['q'][0])
                x = np.r_[generator[0],0.,0.,fit['controls'],generator[1:]/generator[0]]
            else:
                x = np.array(raw[str(near)]['star']['x'])
            mixes = x[3:3+3*near].reshape(near,3)
            slopes = x[4+3*near:-4]
            positions = np.linspace(0.,near-1,depth)
            new_mixes = np.column_stack([np.interp(positions,np.arange(near),v) for v in mixes.T])
            starts.append(np.r_[x[:3],new_mixes.ravel(),x[3+3*near],
                                np.interp(positions,np.arange(near),slopes),x[-4:]])
        if name=='raw':
            starts.append(np.array(out['linked']['x']))
        starts += [x+.08*rng.standard_normal(len(x)) for x in starts]
        direction = rng.standard_normal(len(starts[0]))
        point = starts[-1]
        np.testing.assert_allclose(loss(point)[1]@direction,
            (loss(point+1e-6*direction)[0]-loss(point-1e-6*direction)[0])/2e-6,atol=5e-7)
        fitted = [optimize(loss,x) for x in starts]
        x = min(fitted,key=lambda v:loss(v)[0])
        out[name] = {'x':x.tolist(),'training_F':float(1-loss(x)[0])}
        print('Trained',depth,name,out[name]['training_F'],flush=True)
    return str(depth),out


def score(n):
    fits = json.loads(FITS.read_text())
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    cases = test_seeds(n)
    circ = Circuits(n)
    xp = runtime.xp()
    scores = np.empty((len(cases),2,2))
    for i,seed in enumerate(cases):
        ref = load_ref(DEFAULT,n,int(seed))
        j = ref['J']
        scale = np.linalg.norm(j)/np.sqrt(n)
        k2, raw = templates(j)[:2]
        half = xp.stack([circ.solver.diagonal_for(m) for m in (j,k2,linked_cubic(j),raw)])
        diags = xp.concatenate((half,half[:,::-1]),axis=1)
        quartet = xp.asarray(star(j)[0])
        hgs = xp.asarray(ref['gs_even'])
        gs = xp.concatenate((hgs,hgs[::-1]))/np.sqrt(2.)
        for row,d in enumerate((4,5)):
            rule = bundle['fits'][str(d)]
            r,edge = covariates(ref_to_model(ref),scale,rule,bundle['edge_bounds'])
            for column,name in enumerate(VARIANTS):
                x = np.array(fits[str(d)][name]['x'])
                theta = angles(x[:-3],d,scale,r,edge,rule['center'])[0]
                gen = diags[0]+x[-3]*diags[1]+x[-2]*diags[2+column]+x[-1]*quartet
                phase = xp.exp(-1j*theta[0]*gen)
                state = circ.model.plus.copy()[None,:]
                for mix in theta[3:].reshape(d,3):
                    state *= phase
                    state = walsh_inplace(state,n)
                    state *= xp.exp(-1j*(xp.asarray(mix)@circ.model.shell.T))
                    state = walsh_inplace(state,n)
                scores[i,row,column] = float(abs(state[0]@gs)**2)
                if i==0:
                    np.testing.assert_allclose(float(xp.linalg.norm(state)),1.,atol=1e-10,rtol=0.)
    assert np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1+1e-10
    atomic_npz(OUT/f'depth45_N{n}.npz',seeds=cases,scores=scores)
    print('Scored',n,len(cases),flush=True)


def summarize():
    path = OUT/'fixed_vs_qaoa.csv'
    with path.open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N','L','cases','linked_F_pct','raw_F_pct','qaoa_transfer_F_pct',
                         'qaoa_target_fresh_F_pct','qaoa_target_warm_F_pct',
                         'linked_gain_pp','linked_lo95','linked_hi95','raw_gain_pp','raw_lo95','raw_hi95'])
        for n in SAMPLES:
            with (np.load(OUT/f'learned_cost_N{n}.npz') as linked,
                  np.load(OUT/f'raw_cost_N{n}.npz') as raw,
                  np.load(OUT/f'depth45_N{n}.npz') as new):
                seeds = linked['seeds']
                np.testing.assert_array_equal(seeds,raw['seeds'])
                np.testing.assert_array_equal(seeds,new['seeds'])
                cols = {}
                for d in (1,2,3,6):
                    key = f'L{d}_fixed'
                    cols[d] = np.column_stack([a['scores'][:,a['names'].tolist().index(key)]
                                               for a in (linked,raw)])
                for i,d in enumerate((4,5)):
                    cols[d] = new['scores'][:,i]
            qaoa = []
            for seed in seeds:
                with np.load(QAOA/'scores'/f'N{n}'/f'{seed}.npz') as record:
                    assert int(record['seed'])==seed
                    qaoa.append(record['fidelity'])
            qaoa = 100*np.array(qaoa)
            draws = np.random.default_rng(777+n).integers(len(seeds),size=(6000,len(seeds)))
            for d in range(1,7):
                fixed = 100*cols[d]
                diff = fixed-qaoa[:,d-1,0,None]
                bounds = np.quantile(diff[draws].mean(1),[.025,.975],axis=0)
                stats = np.column_stack((diff.mean(0),bounds.T)).ravel()
                writer.writerow([n,d,len(seeds),*fixed.mean(0),*qaoa[:,d-1].mean(0),*stats])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('train','score','summarize'))
    args = parser.parse_args()
    ctx = get_context('spawn')
    if args.stage=='train':
        with ProcessPoolExecutor(2,mp_context=ctx) as pool:
            write_json(FITS,dict(pool.map(fit_depth,(4,5))))
    elif args.stage=='score':
        with (ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(0,)) as a,
              ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(1,)) as b):
            tasks = [(a,b)[i%2].submit(score,n) for i,n in enumerate((24,15,21,12,18,9,6))]
            for task in tasks:
                task.result()
        summarize()
    else:
        summarize()
