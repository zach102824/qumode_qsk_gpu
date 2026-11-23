"""Compare the old 12-instance fidelity refit to a 30-instance, 100-step BFGS fit."""
import argparse
import csv
import json

from matched_fidelity_refits import FITS, OUT, angles, covariates, load_model, np, optimize, runtime
from target_ensemble_bfgs import COUNTS

TRAIN = range(24,54)
DEPTHS = (3,6)


def benchmark(n, device):
    runtime.acquire(device,activate=True)
    catalog = json.loads(FITS.read_text())
    ensemble = [load_model(n,i,True,ground=True) for i in TRAIN]
    checkpoint_fits = {}
    for depth in DEPTHS:
        fit = catalog['fits'][str(depth)]
        bounds = None if depth==3 else catalog['edge_bounds']
        checkpoints = {}
        step = 0

        def callback(intermediate_result):
            nonlocal step
            step += 1
            if step in (35,100):
                checkpoints[step] = dict(x=intermediate_result.x.tolist(),
                                         training_fidelity=1-float(intermediate_result.fun))
            if step % 10 == 0:
                print(f'N={n} L={depth} step={step} training F={1-intermediate_result.fun:.7f}',flush=True)

        x,status = optimize(ensemble,depth,fit,bounds,True,maxiter=100,callback=callback)
        final = dict(x=x.tolist(),training_fidelity=1-status['final_loss'])
        checkpoints.setdefault(35,final)
        checkpoints[100] = final
        checkpoint_fits[depth] = dict(status=status,checkpoints=checkpoints)
        print(n,depth,status,flush=True)
        (OUT/f'budget_refit_n{n}_fits.json').write_text(json.dumps(checkpoint_fits,indent=2)+'\n')
    del ensemble
    runtime.free_memory_pool()

    with (OUT/f'matched_fidelity_n{n}_scores.csv').open() as src:
        old = {(int(r['seed']),int(r['L'])):(float(r['transfer_F']),float(r['refit_F']))
               for r in csv.DictReader(src) if int(r['L']) in DEPTHS}
    with (OUT/f'budget_refit_n{n}_scores.csv').open('w') as dst:
        w = csv.writer(dst)
        w.writerow(['N','L','seed','transfer_F','F_12_35','F_30_35','F_30_100'])
        for i in range(COUNTS[n]):
            if i in TRAIN:
                continue
            model, scale = load_model(n,i,True,ground=True)
            for depth in DEPTHS:
                fit = catalog['fits'][str(depth)]
                bounds = None if depth==3 else catalog['edge_bounds']
                r,edge = covariates(model,scale,fit,bounds)
                f = []
                for entry in checkpoint_fits[depth]['checkpoints'].values():
                    theta,*_ = angles(np.array(entry['x']),depth,scale,r,edge,fit['center'])
                    f.append(model.fidelity(model.state(theta,depth)))
                w.writerow([n,depth,model.seed,*old[model.seed,depth],*f])
            del model
    print(f'N={n} evaluation complete',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('N',type=int,choices=(18,21))
    parser.add_argument('--device',type=int,choices=(0,1),default=0)
    args=parser.parse_args()
    benchmark(args.N,args.device)
