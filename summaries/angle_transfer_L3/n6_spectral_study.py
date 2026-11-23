"""Learn a field correction using only six-spin spectral features and fidelity labels."""
import argparse
from collections import defaultdict
import csv
import json

from n6_objective_study import (DEPTHS, MODEL_FILE, OUT, RESULTS, load_model, loss_function,
                                minimize, np, runtime, schedule, training_data)

FIT = OUT/'n6_spectral_fits.json'
SCORES = OUT/'n6_spectral_test.csv'
CONFIRM = OUT/'n6_transfer_confirmation.csv'


def fit_spectrum():
    data = training_data()
    edges = np.array([-np.linalg.eigvalsh(m.J)[0] for m in data[-1]])
    edge_mean = float(edges.mean())
    feature = np.log(edge_mean/edges)
    fits = json.loads(MODEL_FILE.read_text())
    candidates = {}
    for depth in DEPTHS:
        linear = fits[str(depth)]['layer_fidelity']
        x = np.r_[linear['x'],0.]
        loss = loss_function(data,{'field_center':linear['center']},depth,'layer_fidelity',feature)
        v = np.random.default_rng(704).normal(size=len(x))
        eps = 1e-6
        value,g = loss(x)
        np.testing.assert_allclose(g@v,(loss(x+eps*v)[0]-loss(x-eps*v)[0])/(2*eps),atol=2e-7)
        opt = minimize(loss,x,jac=True,method='BFGS',options=dict(maxiter=450,gtol=1e-7))
        candidates[str(depth)] = dict(x=opt.x[:-1].tolist(), k=float(opt.x[-1]),edge_mean=edge_mean,
                                      center=linear['center'],status=str(opt.message))
    FIT.write_text(json.dumps(candidates,indent=2)+'\n')


def score(model,scale,depth,name,doc):
    field = model.b/scale
    if name=='spectral':
        edge = -np.linalg.eigvalsh(model.J)[0]/scale
        field *= (doc['edge_mean']/edge)**doc['k']
    theta,_ = schedule(np.array(doc['x']),np.array([field-doc['center']]),depth,
                       name in ('spectral','layer_fidelity'))
    theta[0,0] /= scale
    state = model.state(theta[0],depth)
    return model.fidelity(state), (model.energy(state)-model.e0)/model.n


def run(gpu):
    docs = json.loads(MODEL_FILE.read_text())
    spectral = json.loads(FIT.read_text())
    if gpu:
        runtime.acquire(0,activate=True)
    with SCORES.open('w') as f:
        w=csv.writer(f)
        w.writerow(['N','seed','cohort','depth','trial','F','error_per_spin'])
        for n,indices in [(12,range(60)),(18,range(60)),(21,[*range(12),*range(36,60)])]:
            for i in indices:
                model,scale=load_model(n,i,gpu,ground=True)
                for depth in DEPTHS:
                    w.writerow([n,model.seed,'additional' if n==21 and i>=36 else 'original',
                                depth,'spectral',*score(model,scale,depth,'spectral',spectral[str(depth)])])
                del model
            print('Spectral replay complete',n,flush=True)
    scores = defaultdict(list)
    for path in (RESULTS,SCORES):
        with path.open() as src:
            for row in csv.DictReader(src):
                if int(row['N'])==18:
                    scores[int(row['depth']),row['trial']].append(float(row['F']))
    winners = {d:max((name for depth,name in scores if depth==d),key=lambda name:np.mean(scores[d,name]))
               for d in DEPTHS}
    print('Selected by mean N18 fidelity:',winners,flush=True)
    with CONFIRM.open('w') as f:
        w = csv.writer(f)
        w.writerow(['N','seed','depth','winner','default_F','winner_F','default_error','winner_error'])
        for i in range(12,24):
            model,scale=load_model(21,i,gpu,ground=True)
            for depth,winner in winners.items():
                curr=docs[str(depth)]
                challenger=spectral[str(depth)] if winner=='spectral' else curr[winner]
                f0,e0=score(model,scale,depth,'default',curr['default'])
                f1,e1=score(model,scale,depth,winner,challenger)
                w.writerow([21,model.seed,depth,winner,f0,f1,e0,e1])
            del model


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('train','test'))
    parser.add_argument('--gpu',action='store_true')
    args=parser.parse_args()
    if args.action=='train':
        fit_spectrum()
    else:
        run(args.gpu)
