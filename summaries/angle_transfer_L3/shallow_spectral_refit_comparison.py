"""Extend the clipped spectral transfer comparison to depths one and two."""
import csv
import json

from n6_objective_study import OUT, load_model, loss_function, minimize, np, training_data
from n6_spectral_study import score


def fit_shallow(depths=(1,2)):
    data = training_data()
    edges = np.array([-np.linalg.eigvalsh(m.J)[0] for m in data[-1]])
    edge_mean = float(edges.mean())
    feature = np.log(edge_mean/edges)
    initial = json.loads((OUT/'n6_comparison_depth_fits.json').read_text())
    fits = {}
    for depth in depths:
        doc = initial[str(depth)]
        x = np.r_[doc['frozen'],doc['slopes'][0],np.repeat(doc['slopes'][1],depth),0.]
        loss = loss_function(data,doc,depth,'layer_fidelity',feature)
        eps = 1e-6
        direction = np.random.default_rng(704).normal(size=len(x))
        _, grad = loss(x)
        np.testing.assert_allclose(grad@direction,
                                   (loss(x+eps*direction)[0]-loss(x-eps*direction)[0])/(2*eps),atol=2e-7)
        result = minimize(loss,x,method='BFGS',jac=True,options=dict(maxiter=450,gtol=1e-7))
        fits[depth] = dict(x=result.x[:-1].tolist(), k=float(result.x[-1]),
                           center=doc['field_center'],edge_mean=edge_mean,status=str(result.message))
        print(depth,result.message,flush=True)
    return fits,[float(edges.min()),float(edges.max())]


def benchmark(fits, bounds):
    with (OUT/'shallow_spectral_vs_target_ensemble_per_seed.csv').open('w') as dest:
        w=csv.writer(dest)
        w.writerow(['N','seed','L','transfer_F','refit_F'])
        for n in (6,9,12,15,18,21):
            with (OUT/f'target_ensemble_n{n}_scores.csv').open() as src:
                rows={(int(r['seed']),int(r['L'])):float(r['refit_F'])
                      for r in csv.DictReader(src) if int(r['L']) in fits}
            for seed in sorted({seed for seed,_ in rows}):
                model,scale=load_model(n,seed-(831100000+1000*n),False,ground=True)
                e=-np.linalg.eigvalsh(model.J)[0]/scale
                bounded=np.clip(e,*bounds)
                for depth,doc in fits.items():
                    clipped=dict(doc,edge_mean=doc['edge_mean']*e/bounded)
                    f,_=score(model,scale,depth,'spectral',clipped)
                    w.writerow([n,seed,depth,f,rows[seed,depth]])
                del model
            dest.flush()
            print('Scored',n,flush=True)


if __name__=='__main__':
    fits,bounds=fit_shallow()
    (OUT/'shallow_spectral_fits.json').write_text(json.dumps(dict(fits=fits,edge_bounds=bounds),indent=2)+'\n')
    benchmark(fits,bounds)
