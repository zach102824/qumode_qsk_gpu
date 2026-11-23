"""Score the four checkpoints on the 18 additional N=21 holdout instances."""
import csv
import json
import time

from fidelity_refit_budget import DEPTHS, FITS, OUT, angles, covariates, load_model, np, runtime


if __name__=='__main__':
    n=21
    runtime.acquire(0,activate=True)
    catalog=json.loads(FITS.read_text())
    old=json.loads((OUT/'matched_fidelity_n21_fit.json').read_text())
    refits=OUT/'budget_refit_n21_fits.json'
    for _ in range(120):
        try:
            new=json.loads(refits.read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            new={}
        if all(str(depth) in new for depth in DEPTHS):
            break
        time.sleep(1)
    else:
        raise RuntimeError("The 21-spin refits have not completed")

    with (OUT/'budget_refit_n21_additional_scores.csv').open('w') as dst:
        writer=csv.writer(dst)
        writer.writerow(['N','L','seed','transfer_F','F_12_35','F_30_35','F_30_100'])
        for i in (*range(12,24),*range(54,60)):
            model,scale=load_model(n,i,True,ground=True)
            for depth in DEPTHS:
                key=str(depth)
                doc=catalog['fits'][key]
                bounds=None if depth==3 else catalog['edge_bounds']
                r,edge=covariates(model,scale,doc,bounds)
                vectors=(np.r_[doc['x'],doc['k']],np.array(old[key]['parameters']),
                         np.array(new[key]['checkpoints']['35']['x']),
                         np.array(new[key]['checkpoints']['100']['x']))
                scores=[]
                for x in vectors:
                    theta,*_=angles(x,depth,scale,r,edge,doc['center'])
                    scores.append(model.fidelity(model.state(theta,depth)))
                writer.writerow([n,depth,model.seed,*scores])
            del model
