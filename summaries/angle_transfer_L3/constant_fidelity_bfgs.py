"""Fit a constant Nov3 circuit at each target size using mean fidelity."""
import argparse
import csv
import json
from pathlib import Path

from target_ensemble_bfgs import COUNTS, OUT, TRAIN, cpu, gradients, load_model, minimize, np, runtime
from qumode_qsk_gpu.starts import all_starts

MAXITER = 35
RESTARTS = 2


def train(models, depth, gpu):
    evaluate = gradients.nov3_infidelity_grad if gpu else cpu.nov3_infidelity_grad

    def objective(theta):
        loss = 0.
        grad = np.zeros_like(theta)
        for model in models:
            value,g,_ = evaluate(model,theta,depth)
            loss += value
            grad += g
        return loss/len(models), grad/len(models)

    def initial_loss(theta):
        return 1 - np.mean([m.fidelity(m.state(theta,depth)) for m in models])

    n = models[0].n
    candidates = all_starts(105091 + n, depth, 'nov3')
    ranked = sorted(candidates,key=lambda start: initial_loss(start['x']))
    runs = []
    for start in ranked[:RESTARTS]:
        opt = minimize(objective,start['x'],method='BFGS',jac=True,
                       options=dict(maxiter=MAXITER,gtol=1e-6))
        runs.append(dict(angles=opt.x.tolist(),loss=float(opt.fun),status=str(opt.message),
                         iterations=int(opt.nit),evaluations=int(opt.nfev),
                         converged=bool(opt.success),start=int(start['start_index'])))
    best = min(runs,key=lambda r:r['loss'])
    return dict(selected=best,starts=runs)


def benchmark(sizes,gpu,device=0,output=OUT):
    if gpu:
        runtime.acquire(device,activate=True)
    for n in sizes:
        models = [load_model(n,i,gpu,ground=True)[0] for i in TRAIN]
        fits = {}
        for depth in range(1,7):
            fits[depth] = train(models,depth,gpu)
            print(n,depth,fits[depth]['selected']['loss'],
                  [r['iterations'] for r in fits[depth]['starts']],flush=True)
        del models
        (output/f'constant_fidelity_n{n}_fits.json').write_text(json.dumps(fits,indent=2)+'\n')
        schedules = {depth:np.array(doc['selected']['angles']) for depth,doc in fits.items()}
        with (OUT/f'matched_fidelity_n{n}_scores.csv').open() as src:
            transfer = {(int(r['seed']),int(r['L'])):float(r['transfer_F']) for r in csv.DictReader(src)}
        with (output/f'constant_fidelity_n{n}_scores.csv').open('w') as dst:
            w = csv.writer(dst)
            w.writerow(['N','L','seed','transfer_F','constant_F'])
            for i in range(COUNTS[n]):
                if i in TRAIN:
                    continue
                model,_ = load_model(n,i,gpu,ground=True)
                for depth,theta in schedules.items():
                    f = model.fidelity(model.state(theta,depth))
                    w.writerow([n,depth,model.seed,transfer[model.seed,depth],f])
                del model
        print('Scored',n,flush=True)
        if gpu:
            runtime.free_memory_pool()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sizes',type=int,nargs='+',choices=tuple(COUNTS))
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--output',type=Path,default=OUT)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    benchmark(args.sizes,args.gpu,args.device,args.output)
