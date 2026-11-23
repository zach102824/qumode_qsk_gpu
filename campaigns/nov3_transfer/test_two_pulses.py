"""Two-layer cubic plus star with a tied pulse or a learned division of its duration."""
import csv
import json
from field_star import DEFAULT, OUT, covariates, load_ref, np, ref_to_model, objective, star, templates, training_data
from production import angles, cpu, minimize, write_json
from shallow_structure import walsh


def main():
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    models,powers=training_data(json.loads((DEFAULT/'manifest.json').read_text()))
    features=np.stack([[p[0],p[1],star(m.J)[0]] for m,p in zip(models,powers)])
    ref=bundle['fits']['2']
    x0=np.r_[ref['x'],ref['k'],ref['x'][1],0.,0.]
    x0[1:3]=0
    rng=np.random.default_rng(1532)
    fits={}
    for split,label in ((False,'tied'),(True,'split')):
        fun=objective(2,features,models,bundle,split_two_layers=split)
        if split:
            x0=np.r_[fits['tied'],0.]
        direction=rng.normal(size=len(x0))
        num=(fun(x0+1e-6*direction)[0]-fun(x0-1e-6*direction)[0])/2e-6
        np.testing.assert_allclose(fun(x0)[1]@direction,num,atol=3e-7)
        starts=[x0,x0+.08*rng.normal(size=len(x0)),x0+.2*rng.normal(size=len(x0))]
        opt=min((minimize(fun,s,jac=True,method='BFGS',options={'maxiter':400,'gtol':1e-7}) for s in starts),key=lambda o:o.fun)
        fits[label]=opt.x.tolist()
    write_json(OUT/'L2_shallow_fits.json',fits)
    sample=list(csv.DictReader((OUT/'shallow_structure.csv').open()))
    rows=[]
    for record in sample:
        n,seed=int(record['N']),int(record['seed'])
        target=load_ref(DEFAULT,n,seed)
        j=target['J']
        m=cpu.Model(n,seed,float(target['B']),J=j)
        gs=np.r_[target['gs_even'],target['gs_even'][::-1]]/np.sqrt(2.)
        scale=np.linalg.norm(j)/np.sqrt(n)
        r,edge=covariates(ref_to_model(target),scale,ref,bundle['edge_bounds'])
        cubic=cpu._zz_diag(templates(j)[1],n)
        quartet=star(j)[0]
        vals=[]
        for label,v in fits.items():
            x=np.array(v)
            ratio=x[-1] if label=='split' else 0.
            if label=='split':
                x=x[:-1]
            theta=angles(x[:-3],2,scale,r,edge,ref['center'])[0]
            gen=m.diags[0]+x[-3]*m.diags[1]+x[-2]*cubic+x[-1]*quartet
            psi=m.plus.copy()
            for ell,b in enumerate(theta[3:].reshape(2,3)):
                psi*=np.exp(-1j*theta[0]*(1+(1-2*ell)*ratio)*gen)
                psi=walsh(psi)/np.sqrt(len(psi))
                psi*=np.exp(-1j*(m.shell@b))
                psi=walsh(psi)/np.sqrt(len(psi))
            vals.append(abs(gs@psi)**2)
        rows.append((n,seed,*vals))
    with (OUT/'two_pulses.csv').open('w',newline='') as dst:
        writer=csv.writer(dst)
        writer.writerow(['N','seed','tied_F','split_F'])
        writer.writerows(rows)
    for n in (12,15):
        print(n,np.mean([row[2:] for row in rows if row[0]==n],axis=0))
    print('fractional split',fits['split'][-1])


if __name__=='__main__':
    main()
