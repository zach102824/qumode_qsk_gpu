"""Train on a crossed six-spin disorder/field grid."""
import argparse
import csv
import json

from full_budget_refit import COUNTS, TRAIN
from matched_fidelity_refits import FITS, OUT, angles, covariates, load_model, np, runtime
from n6_catchup_study import DEPTH
from n6_objective_study import cpu, loss_function, minimize, training_data

MODEL = OUT/'n6_field_grid_fits.json'


def train():
    baseline=json.loads(FITS.read_text())['fits'][str(DEPTH)]
    models=[]
    for model in training_data()[-1]:
        for field in np.linspace(.35,1.35,5):
            sample=cpu.Model(6,model.seed,float(field),J=model.J,compute_gs=True)
            assert sample.residual < 1e-8
            models.append(sample)
    data=(np.array([m.b for m in models]), np.stack([m.diags for m in models],axis=1),
          np.stack([m.gs.real for m in models]),models[0].shell,models)
    edge=np.array([-np.linalg.eigvalsh(m.J)[0] for m in models])
    objective=loss_function(data,{'field_center':baseline['center']},DEPTH,'layer_fidelity',np.log(baseline['edge_mean']/edge))
    initial=np.r_[baseline['x'],baseline['k']]
    split=np.array(json.loads((OUT/'n6_catchup_fits.json').read_text())['split']['x'])
    results={}
    for name,x in [('grid',initial),('grid_split',split)]:
        fit=minimize(objective,x,jac=True,method='BFGS',options=dict(gtol=1e-7,maxiter=400))
        results[name]=dict(x=fit.x.tolist(),status=str(fit.message),training_fidelity=1-fit.fun)
        print(name,fit.message,1-fit.fun,flush=True)
    MODEL.write_text(json.dumps(results,indent=2)+'\n')


def score():
    runtime.acquire(0,activate=True)
    catalog=json.loads(FITS.read_text())
    fit=catalog['fits'][str(DEPTH)]
    bounds=catalog['edge_bounds']
    trials={name:np.array(doc['x']) for name,doc in json.loads(MODEL.read_text()).items()}
    with (OUT/'n6_field_grid_per_seed.csv').open('w') as dst:
        w=csv.writer(dst)
        w.writerow(['N','seed','trial','F'])
        for n in (18,21):
            for i in range(COUNTS[n]):
                if i in TRAIN:
                    continue
                model,scale=load_model(n,i,True,ground=True)
                r,edge=covariates(model,scale,fit,bounds)
                for name,x in trials.items():
                    theta,*_=angles(x,DEPTH,scale,r,edge,fit['center'])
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
        score()
