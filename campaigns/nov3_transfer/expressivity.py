"""Compare target-instance BFGS fidelity fits for fixed-cost Nov3 and QAOA."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from compare_fixed_qaoa import QAOA
from field_star import OUT, star, templates
from fixed_pulse_profile import linked_cubic
from fixed_qaoa_energy import fixed_rules
from production import (DEFAULT, angles, covariates, load_ref, minimize, np,
                        ref_to_model, runtime, worker_init, write_json)
from production_reference import ReferenceSolver
from qaoa_matched import EvenQAOA, angles as qaoa_angles, features

OUTPUT = OUT/'per_instance_bfgs'
SIZES = {6:10,12:10,15:10,18:6}
LARGE_SIZES = {21:4,24:2}
DEPTHS = (1,3,5,6)
DRAW = 874107
MAXITER = 160
LARGE_MAXITER = 500


class FixedCost:
    """Adjoint in the normalized even spin-flip basis."""
    def __init__(self, sim, n):
        self.sim = sim
        reps = np.arange(sim.dim,dtype=np.int32)
        even_weight = (n-sim.xp.asnumpy(sim.mixer))//2
        # Select the full X-basis words with even Hamming weight.
        low_weight = np.unpackbits(reps.view(np.uint8)).reshape(len(reps),32).sum(1)
        labels = reps+((low_weight.astype(np.int32)%2)<<(n-1))
        groups = np.arange(n).reshape(3,-1).T
        shell = np.zeros((len(labels),3))
        for group in groups:
            w = ((labels[:,None]>>group)&1).sum(1)
            shell += np.column_stack((w,w*(w-1)/2,w*(w-1)*(w-2)/6))
        np.testing.assert_array_equal(shell[:,0],even_weight)
        self.shell = sim.xp.asarray(shell.T.copy())

    def evaluate(self, x, generators, gs, grad=True, *, field=None, physical_diag=None):
        xp = self.sim.xp
        transform = self.sim.transform
        x = xp.asarray(x)
        num_cost = generators.shape[0]
        phase = xp.exp(-1j*(x[:num_cost]@generators))
        psi = xp.full((1,self.sim.dim),1/np.sqrt(self.sim.dim),dtype=xp.complex128)
        history = []
        mixes = x[num_cost:].reshape(-1,3)
        for ell,beta in enumerate(mixes):
            a = psi*phase
            rot = xp.exp(-1j*(beta@self.shell))
            c = transform(a.copy() if grad else a)*rot
            if grad:
                history.append((a,c,rot))
            if field is not None and ell == len(mixes)-1:
                magnetization = (abs(c[0])**2)@self.sim.mixer
            psi = transform(c.copy() if grad else c)
        overlap = psi[0]@gs
        loss = 1-abs(overlap)**2
        if not grad:
            if field is not None:
                return float(loss),float((abs(psi[0])**2)@physical_diag-field*magnetization)
            return float(loss)
        adj = (-overlap*gs)[None,:]
        g = xp.zeros_like(x)
        for ell,(a,c,rot) in reversed(list(enumerate(history))):
            adj = transform(adj)
            start = num_cost+3*ell
            g[start:start+3] = self.shell@(2*(adj.conj()*c).imag).ravel()
            adj = transform(adj*rot.conj())
            g[:num_cost] += generators@(2*(adj.conj()*a).imag).ravel()
            adj *= phase.conj()
        loss, g = runtime.pack_to_host(loss.reshape(1),g)
        return float(loss.ravel()[0]),g.ravel()


def fit(loss, starts, maxiter):
    results = []
    for label,x in starts.items():
        best = [float('inf'),x.copy()]
        calls = 0

        def tracked(v):
            nonlocal calls
            value,grad = loss(v)
            calls += 1
            if value < best[0]:
                best[:] = value,v.copy()
            return value,grad

        result = minimize(tracked,x,jac=True,method='BFGS',options={'maxiter':maxiter,'gtol':1e-7})
        value, gradient = loss(best[1])
        results.append(dict(start=label,F=1-value,x=best[1].tolist(),calls=calls,
                            iterations=int(result.nit),status=int(result.status),
                            gradient_inf=float(np.max(abs(gradient)))))
    return dict(best=max(results,key=lambda r:r['F']),runs=results)


def starts(x,rng,kind,depth):
    cold = rng.normal(0,.28,len(x))
    if kind=='fixed':
        cold[:4] /= np.sqrt(depth)
    else:
        cold[::2] /= np.sqrt(depth)
    return {'transfer':x, 'perturbed_transfer':x+rng.normal(0,.12,len(x)), 'cold':cold}


def run(n, seeds, output, maxiter):
    solver = ReferenceSolver(n)
    xp = solver.xp
    qsim = EvenQAOA(n,xp)
    fixed = FixedCost(qsim,n)
    qconfig = json.loads((QAOA/'config.json').read_text())
    qfits = json.loads((QAOA/'transfer.json').read_text())
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    rules = fixed_rules()
    with (np.load(OUT/f'learned_cost_N{n}.npz') as linked,
          np.load(OUT/f'depth45_N{n}.npz') as middle,
          np.load(OUT/f'raw_cost_N{n}.npz') as raw):
        np.testing.assert_array_equal(linked['seeds'],middle['seeds'])
        np.testing.assert_array_equal(linked['seeds'],raw['seeds'])
        f0 = {}
        for i,seed in enumerate(linked['seeds']):
            f0[int(seed)] = {
                1:linked['scores'][i,linked['names'].tolist().index('L1_fixed')],
                3:linked['scores'][i,linked['names'].tolist().index('L3_fixed')],
                5:middle['scores'][i,1,0],
                6:raw['scores'][i,raw['names'].tolist().index('L6_fixed')],
            }
    for seed in seeds:
        path = output/f'N{n}_{seed}.json'
        rows = json.loads(path.read_text()) if path.exists() else {}
        if len(rows)==len(DEPTHS):
            continue
        ref = load_ref(DEFAULT,n,seed)
        j, b = ref['J'], float(ref['B'])
        s = np.linalg.norm(j)/np.sqrt(n)
        k2, raw3 = templates(j)[:2]
        ds = [solver.diagonal_for(mat/s) for mat in (j,k2,linked_cubic(j),raw3)]
        quart = xp.asarray(star(j)[0][:qsim.dim]/s)
        diag = ds[0]
        gs = xp.asarray(ref['gs_even'])
        gen = {kind:xp.stack((diag,ds[1],ds[idx],quart)) for kind,idx in [('linked',2),('raw',3)]}
        with np.load(QAOA/'scores'/f'N{n}'/f'{seed}.npz') as a:
            q0 = a['fidelity'][:,0]
        for d in DEPTHS:
            if str(d) in rows:
                continue
            rule = bundle['fits'][str(d)]
            r,edge = covariates(ref_to_model(ref),s,rule,bundle['edge_bounds'])
            x = rules[d-1]
            theta = angles(x[:-3],d,s,r,edge,rule['center'])[0]
            xf = np.r_[theta[0]*s*np.r_[1.,x[-3:]],theta[3:]]
            xq = qaoa_angles(np.asarray(qfits[str(d)]['x']),d,*map(np.asarray,features(j,b,qconfig)),
                             qconfig['center'])[0]
            xq[::2] *= s
            gs_gen = gen['raw' if d==6 else 'linked']

            def obj_fixed(v):
                return fixed.evaluate(v,gs_gen,gs)

            def obj_qaoa(v):
                loss,grad = qsim.evaluate(v[None,:],diag,gs,True)
                loss,grad = runtime.pack_to_host(loss,grad)
                return float(loss.ravel()[0]),grad.ravel()

            np.testing.assert_allclose(1-fixed.evaluate(xf,gs_gen,gs,False),f0[seed][d],atol=2e-8,rtol=0)
            np.testing.assert_allclose(float(qsim.evaluate(xq[None,:],diag,gs,False)[0]),q0[d-1],
                                       atol=2e-8,rtol=0)
            if seed==seeds[0]:
                rng = np.random.default_rng([DRAW,n,d])
                for obj,base in ((obj_fixed,xf),(obj_qaoa,xq)):
                    x_audit = base+rng.normal(0,.08,len(base))
                    v = rng.normal(size=len(base))
                    truth = (obj(x_audit+1e-6*v)[0]-obj(x_audit-1e-6*v)[0])/2e-6
                    np.testing.assert_allclose(obj(x_audit)[1]@v,truth,atol=6e-7,rtol=1e-6)
            result = {kind:fit(obj,starts(base,np.random.default_rng([DRAW,seed,d,k]),kind,d),maxiter)
                      for k,(kind,obj,base) in enumerate((('fixed',obj_fixed,xf),('qaoa',obj_qaoa,xq)))}
            rows[str(d)] = result
            write_json(path,rows)
        print('Finished',n,seed,flush=True)


def summarize(samples, output, maxiter):
    with (output/'summary.csv').open('w',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['N','L','cases','fixed_F_pct','qaoa_F_pct','fixed_minus_qaoa_pp',
                    'lo95_pp','hi95_pp','fixed_wins','qaoa_wins','ties_0.01pp',
                    'fixed_median_total_calls','qaoa_median_total_calls','fixed_best_hit_cap','qaoa_best_hit_cap'])
        for n,seeds in samples.items():
            files = [json.loads((output/f'N{n}_{seed}.json').read_text()) for seed in seeds]
            idx = np.random.default_rng(DRAW+n).integers(len(seeds),size=(10000,len(seeds)))
            for d in DEPTHS:
                pairs = [[item[str(d)][kind] for kind in ('fixed','qaoa')] for item in files]
                f = 100*np.array([[r['best']['F'] for r in pair] for pair in pairs])
                diff = f[:,0]-f[:,1]
                calls = np.array([[sum(run['calls'] for run in r['runs']) for r in pair] for pair in pairs])
                caps = np.sum([[r['best']['iterations']>=maxiter for r in pair] for pair in pairs],axis=0)
                w.writerow([n,d,len(seeds),*f.mean(0),diff.mean(),*np.quantile(diff[idx].mean(1),[.025,.975]),
                            np.sum(diff>.01),np.sum(diff<-.01),np.sum(abs(diff)<=.01),*np.median(calls,axis=0),*caps])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--large',action='store_true',help='Run N=21 and 24 with a 500-iteration cap')
    args = parser.parse_args()
    sizes = LARGE_SIZES if args.large else SIZES
    output = OUTPUT/'large' if args.large else OUTPUT
    maxiter = LARGE_MAXITER if args.large else MAXITER
    samples = {}
    for n,count in sizes.items():
        with np.load(OUT/f'learned_cost_N{n}.npz') as a:
            samples[n] = sorted(np.random.default_rng(DRAW+n).choice(a['seeds'],count,replace=False).tolist())
    write_json(output/'design.json',dict(samples=samples,depths=DEPTHS,starts=3,
                                        maxiter=maxiter,objective='infidelity',seed=DRAW))
    ctx = get_context('spawn')
    with (ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(0,)) as a,
          ProcessPoolExecutor(1,mp_context=ctx,initializer=worker_init,initargs=(1,)) as b):
        jobs = [pool.submit(run,n,seeds[i::2],output,maxiter)
                for n,seeds in samples.items() for i,pool in enumerate((a,b))]
        for job in jobs:
            job.result()
    summarize(samples,output,maxiter)


if __name__=='__main__':
    main()
