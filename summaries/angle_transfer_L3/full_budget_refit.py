"""Complete the six-depth comparison under the 30-instance, 100-iteration protocol."""
import argparse
import csv
import json

from fidelity_refit_budget import FITS, OUT, TRAIN, angles, covariates, load_model, np, optimize, runtime

COUNTS = {6:70,9:60,12:60,15:60,18:60,21:60}
DEPTHS = tuple(range(1,7))


def fit_path(n, depth):
    return OUT/f'full_budget_n{n}_l{depth}_fit.json'


def specs(n, depths, gpu):
    catalog = json.loads(FITS.read_text())
    existing = OUT/f'budget_refit_n{n}_fits.json'
    reusable = json.loads(existing.read_text()) if existing.exists() else {}
    ensemble = None
    for depth in depths:
        path = fit_path(n,depth)
        if path.exists():
            continue
        if str(depth) in reusable:
            saved = reusable[str(depth)]
            doc = dict(parameters=saved['checkpoints']['100']['x'], **saved['status'])
        else:
            if ensemble is None:
                ensemble = [load_model(n,i,gpu,ground=True) for i in TRAIN]
            fit = catalog['fits'][str(depth)]
            bounds = None if depth==3 else catalog['edge_bounds']

            def callback(intermediate_result):
                nonlocal iteration
                iteration += 1
                if iteration % 25 == 0:
                    print(f'N={n} L={depth} iteration={iteration} train_F={1-intermediate_result.fun:.6f}',flush=True)

            iteration = 0
            x, status = optimize(ensemble,depth,fit,bounds,gpu,maxiter=100,callback=callback)
            doc = dict(parameters=x.tolist(),**status)
            print(n,depth,status,flush=True)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(doc,indent=2)+'\n')
        tmp.replace(path)


def score(n,gpu):
    catalog=json.loads(FITS.read_text())
    refits={d:json.loads(fit_path(n,d).read_text()) for d in DEPTHS}
    path=OUT/f'full_budget_n{n}_scores.csv'
    with path.with_suffix('.tmp').open('w') as dst:
        w=csv.writer(dst)
        w.writerow(['N','L','seed','transfer_F','refit_F'])
        for i in range(COUNTS[n]):
            if i in TRAIN:
                continue
            model,scale=load_model(n,i,gpu,ground=True)
            for d,doc in refits.items():
                fit=catalog['fits'][str(d)]
                r,edge=covariates(model,scale,fit,None if d==3 else catalog['edge_bounds'])
                scores=[]
                for x in (np.r_[fit['x'],fit['k']],np.array(doc['parameters'])):
                    theta,*_=angles(x,d,scale,r,edge,fit['center'])
                    scores.append(model.fidelity(model.state(theta,d)))
                w.writerow([n,d,model.seed,*scores])
            del model
    path.with_suffix('.tmp').replace(path)
    print('Test scores complete',n,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('N',type=int,nargs='+',choices=tuple(COUNTS))
    parser.add_argument('--device',type=int,choices=(0,1))
    parser.add_argument('--depths',type=int,nargs='+',choices=DEPTHS,default=DEPTHS)
    args=parser.parse_args()
    gpu=args.device is not None
    if gpu:
        runtime.acquire(args.device,activate=True)
    for n in args.N:
        specs(n,args.depths,gpu)
        if gpu:
            runtime.free_memory_pool()
        if all(fit_path(n,d).exists() for d in DEPTHS):
            score(n,gpu)
            if gpu:
                runtime.free_memory_pool()
