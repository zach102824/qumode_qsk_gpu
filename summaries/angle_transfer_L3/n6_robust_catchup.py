"""Train a six-spin-only spectral predictor under moderate circuit perturbations."""
import argparse
import csv
import json

from full_budget_refit import COUNTS, TRAIN
from matched_fidelity_refits import FITS, OUT, angles, covariates, load_model, np, runtime
from n6_catchup_study import DEPTH, P
from n6_objective_study import loss_function, minimize, training_data

MODEL=OUT/'n6_robust_fits.json'


def train():
    spectral=json.loads(FITS.read_text())['fits'][str(DEPTH)]
    fields,diags,gs,shell,models=training_data()
    edge=np.array([-np.linalg.eigvalsh(m.J)[0] for m in models])
    initial=np.r_[spectral['x'],spectral['k']]
    split=np.array(json.loads((OUT/'n6_catchup_fits.json').read_text())['split']['x'])
    repetitions=8
    data=(np.tile(fields,repetitions),np.tile(diags,(1,repetitions,1)),
          np.tile(gs,(repetitions,1)),shell,None)
    feature=np.tile(np.log(spectral['edge_mean']/edge),repetitions)
    scale=np.ones((repetitions,len(models),P))
    for i,(cost,mixer) in enumerate(((.94,.95),(.94,1.05),(1.06,.95),(1.06,1.05)),4):
        scale[i,:,0]=cost
        scale[i,:,3:]=mixer
    x0s={'robust':initial,'robust_split':split}
    objective=loss_function(data,{'field_center':spectral['center']},DEPTH,'layer_fidelity',
                            feature,angle_scale=scale.reshape(-1,P))
    candidates={}
    for name,x in x0s.items():
        direction=np.random.default_rng(6306).normal(size=len(x))
        eps=1e-6
        np.testing.assert_allclose(objective(x)[1]@direction,
                                   (objective(x+eps*direction)[0]-objective(x-eps*direction)[0])/(2*eps),
                                   atol=2e-7)
        fit=minimize(objective,x,jac=True,method='BFGS',options=dict(gtol=1e-7,maxiter=350))
        candidates[name]=dict(x=fit.x.tolist(),status=str(fit.message),training_fidelity=1-fit.fun)
        print(name,fit.message, 1-fit.fun,flush=True)
    MODEL.write_text(json.dumps(candidates,indent=2)+'\n')


def benchmark():
    runtime.acquire(0,activate=True)
    catalog=json.loads(FITS.read_text())
    fit=catalog['fits'][str(DEPTH)]
    trials=json.loads(MODEL.read_text())
    with (OUT/'n6_robust_per_seed.csv').open('w') as dst:
        w=csv.writer(dst)
        w.writerow(['N','seed','trial','F'])
        for n in (18,21):
            for i in range(COUNTS[n]):
                if i in TRAIN:
                    continue
                model,scale=load_model(n,i,True,ground=True)
                r,e=covariates(model,scale,fit,catalog['edge_bounds'])
                for name,doc in trials.items():
                    theta,*_=angles(np.array(doc['x']),DEPTH,scale,r,e,fit['center'])
                    w.writerow([n,model.seed,name,model.fidelity(model.state(theta,DEPTH))])
                del model
            dst.flush()
            print('Scored',n,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('train','test'))
    if p.parse_args().action=='train':
        train()
    else:
        benchmark()
