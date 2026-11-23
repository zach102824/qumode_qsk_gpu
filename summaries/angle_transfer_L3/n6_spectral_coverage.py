"""Exploratory six-spin spectral coverage and extrapolation controls."""
import argparse
import csv
import json

from n6_objective_study import DEPTHS, MODEL_FILE, OUT, cpu, load_model, loss_function, minimize, np, runtime, training_data
from n6_spectral_study import FIT, score


def extra_models():
    rng = np.random.default_rng(606123)
    pairs = np.triu_indices(6, 1)
    bins = np.linspace(1.65, 2.05, 6)
    collected = [[] for _ in range(5)]
    while any(len(group)<14 for group in collected):
        mats = np.zeros((2048,6,6))
        mats[:,pairs[0],pairs[1]] = rng.normal(size=(len(mats),15))
        mats += mats.transpose(0,2,1).copy()
        mats /= np.sqrt((mats**2).sum(axis=(1,2))/6)[:,None,None]
        edges = -np.linalg.eigvalsh(mats)[:,0]
        for j,group in enumerate(collected):
            matches = np.flatnonzero((edges>=bins[j]) & (edges<bins[j+1]))[:14-len(group)]
            group.extend(mats[k].copy() for k in matches)
    added = []
    for group in collected:
        for J,field in zip(group,rng.permutation(np.linspace(.35,1.35,len(group)))):
            m = cpu.Model(6,7106000+len(added),field,J=J,compute_gs=True)
            assert m.residual<1e-8
            added.append(m)
    return added


def train_coverage():
    spectral = json.loads(FIT.read_text())
    models = training_data()[-1] + extra_models()
    data = (np.array([m.b for m in models]),np.stack([m.diags for m in models],axis=1),
            np.stack([m.gs.real for m in models]),models[0].shell,models)
    edges = np.array([-np.linalg.eigvalsh(m.J)[0] for m in models])
    expanded = {}
    for depth in DEPTHS:
        doc = spectral[str(depth)]
        # Keep the same reference units as the 70-instance fit.
        feature = np.log(doc['edge_mean']/edges)
        obj = loss_function(data,{'field_center':doc['center']},depth,'layer_fidelity',feature)
        opt = minimize(obj,np.r_[doc['x'],doc['k']],method='BFGS',jac=True,
                       options=dict(maxiter=450,gtol=1e-7))
        expanded[str(depth)] = dict(doc,x=opt.x[:-1].tolist(),k=opt.x[-1],status=str(opt.message))
    (OUT/'n6_spectral_coverage_fits.json').write_text(json.dumps(expanded,indent=2)+'\n')


def benchmark():
    runtime.acquire(0,activate=True)
    spectral=json.loads(FIT.read_text())
    expanded=json.loads((OUT/'n6_spectral_coverage_fits.json').read_text())
    defaults=json.loads(MODEL_FILE.read_text())
    train_edges=[-np.linalg.eigvalsh(m.J)[0] for m in training_data()[-1]]
    with (OUT/'n6_spectral_coverage_test.csv').open('w') as dst:
        w=csv.writer(dst)
        w.writerow(['N','seed','L','trial','F','error_per_spin'])
        for n,count in [(12,60),(18,60),(21,60)]:
            for i in range(count):
                m,s=load_model(n,i,True,ground=True)
                edge=-np.linalg.eigvalsh(m.J)[0]/s
                bounded=float(np.clip(edge,min(train_edges),max(train_edges)))
                for depth in DEPTHS:
                    base=spectral[str(depth)]
                    # Replacing edge_mean by this value implements clipping the input edge.
                    clipped=dict(base,edge_mean=base['edge_mean']*edge/bounded)
                    trials=[('default',defaults[str(depth)]['default']),('spectral',base),
                            ('clipped',clipped),('expanded',expanded[str(depth)])]
                    for name,doc in trials:
                        evaluator='default' if name=='default' else 'spectral'
                        w.writerow([n,m.seed,depth,name,*score(m,s,depth,evaluator,doc)])
                del m
                dst.flush()
            print('Replay complete',n,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('train','test'))
    if p.parse_args().action=='train':
        train_coverage()
    else:
        benchmark()
