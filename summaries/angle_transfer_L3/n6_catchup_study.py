"""Test six-spin-only loss and initialization variants at L=6."""
import argparse
import csv
import json

from full_budget_refit import COUNTS, TRAIN, fit_path
from matched_fidelity_refits import FITS, OUT, angles, covariates, load_model, np, runtime
from n6_objective_study import loss_function, minimize, training_data

DEPTH = 6
P = 3+3*DEPTH
CANDIDATES = OUT/'n6_catchup_fits.json'


def depth_double(shallow):
    """Embed L=3 into L=6 by halving the cost phase and inserting identity mixers."""
    x = np.asarray(shallow['x'])
    out = np.zeros(P+DEPTH+2)
    out[:3] = x[:3]
    out[0] *= .5
    out[6:P:6] = x[3:12:3]
    out[7:P:6] = x[4:12:3]
    out[8:P:6] = x[5:12:3]
    out[P] = x[12]
    out[P+1:-1] = np.repeat(x[13:16],2)
    out[-1] = shallow['k']
    return out


def train():
    data = training_data()
    models = data[-1]
    raw = json.loads((OUT/'n6_spectral_fits.json').read_text())
    baseline = raw['6']
    shallow = raw['3']
    np.testing.assert_allclose([baseline['center'],baseline['edge_mean']],
                               [shallow['center'],shallow['edge_mean']],atol=1e-13,rtol=0)
    edges = np.array([-np.linalg.eigvalsh(m.J)[0] for m in models])
    z = np.log(baseline['edge_mean']/edges)
    base = np.r_[baseline['x'],baseline['k']]
    doubled = depth_double(shallow)
    usual = loss_function(data,{'field_center':baseline['center']},DEPTH,'layer_fidelity',z)
    shallow_loss = loss_function(data,{'field_center':shallow['center']},3,'layer_fidelity',z)
    np.testing.assert_allclose(usual(doubled)[0],shallow_loss(np.r_[shallow['x'],shallow['k']])[0],
                               atol=1e-13,rtol=0)
    rng = np.random.default_rng(63021)
    docs = {}
    for name,start,geometric in [('split',doubled,False),('log',base,True),
                                  ('split_log',doubled,True)]:
        objective = loss_function(data,{'field_center':baseline['center']},DEPTH,
                                  'layer_fidelity',z,log_fidelity=geometric)
        direction = rng.normal(size=len(start))
        eps = 1e-6
        np.testing.assert_allclose(objective(start)[1]@direction,
                                   (objective(start+eps*direction)[0]-objective(start-eps*direction)[0])/(2*eps),
                                   atol=2e-7)
        fit = minimize(objective,start,jac=True,method='BFGS',
                       options=dict(maxiter=450,gtol=1e-7))
        docs[name] = dict(x=fit.x.tolist(),mean_training_fidelity=1-usual(fit.x)[0],
                          iterations=fit.nit,status=str(fit.message))
        print(name,docs[name]['mean_training_fidelity'],fit.nit,fit.message,flush=True)
    CANDIDATES.write_text(json.dumps(docs,indent=2)+'\n')


def benchmark(device):
    runtime.acquire(device,activate=True)
    fit = json.loads(FITS.read_text())['fits'][str(DEPTH)]
    bounds = json.loads(FITS.read_text())['edge_bounds']
    base = np.r_[fit['x'],fit['k']]
    trials = {name:np.array(doc['x']) for name,doc in json.loads(CANDIDATES.read_text()).items()}
    with (OUT/'n6_catchup_per_seed.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['N','seed','trial','F'])
        for n in (9,18,21):
            refit = np.array(json.loads(fit_path(n,DEPTH).read_text())['parameters'])
            for i in range(COUNTS[n]):
                if i in TRAIN:
                    continue
                model,scale = load_model(n,i,True,ground=True)
                r,e = covariates(model,scale,fit,bounds)
                t0,*_=angles(base,DEPTH,scale,r,e,fit['center'])
                t1,*_=angles(refit,DEPTH,scale,r,e,fit['center'])
                mix_only = np.r_[t0[:3],t1[3:]]
                cost_only = np.r_[t1[:3],t0[3:]]
                for name,theta in [('default',t0),('refit',t1),('cost_only',cost_only),
                                   ('mixer_only',mix_only)]:
                    w.writerow([n,model.seed,name,model.fidelity(model.state(theta,DEPTH))])
                for name,x in trials.items():
                    theta,*_=angles(x,DEPTH,scale,r,e,fit['center'])
                    w.writerow([n,model.seed,name,model.fidelity(model.state(theta,DEPTH))])
                del model
            f.flush()
            print('Scored',n,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('train','test'))
    parser.add_argument('--device',type=int,default=0)
    args=parser.parse_args()
    if args.action=='train':
        train()
    else:
        benchmark(args.device)
