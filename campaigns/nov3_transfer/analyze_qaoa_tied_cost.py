"""Measure the cost of tying the QAOA interaction angle across layers at N=6."""
import csv
import json

from production import DEFAULT, minimize, np
from qaoa_matched import small_training, start, SEED


def main():
    matched = DEFAULT.parent/'qaoa_matched_transfer'
    config = json.loads((matched/'config.json').read_text())
    objective = small_training(json.loads((DEFAULT/'manifest.json').read_text()),config)
    baseline = json.loads((matched/'transfer.json').read_text())
    with (matched/'tied_cost_train.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['L','tied_train_F_pct','independent_train_F_pct'])
        for depth in (1,2,3,6):
            rng = np.random.default_rng(SEED + depth)
            def restricted(v):
                params = np.empty(3*depth+2)
                params[:2*depth:2] = v[0]
                params[1:2*depth:2] = v[1:depth+1]
                params[2*depth:] = v[depth+1:]
                loss,g = objective(params,depth)
                return loss,np.r_[g[:2*depth:2].sum(),g[1:2*depth:2],g[2*depth:]]
            pilots = []
            for _ in range(12):
                x = start(rng,depth,.4)
                v = np.r_[x[0],x[1:2*depth:2],x[2*depth:]]
                pilots.append(minimize(restricted,v,jac=True,method='BFGS',options={'maxiter':12}))
            fits = [minimize(restricted,r.x,jac=True,method='BFGS',options={'maxiter':400,'gtol':1e-7})
                    for r in sorted(pilots,key=lambda r:r.fun)[:3]]
            writer.writerow([depth,100*(1-min(r.fun for r in fits)),100*baseline[str(depth)]['training_F']])


if __name__ == '__main__':
    main()
