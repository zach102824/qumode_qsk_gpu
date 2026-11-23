"""Distinguish magnitude mismatch and shell phase constraints for one cost pulse."""
import csv
import json

from field_star import DEFAULT, OUT, angles, covariates, load_ref, np, ref_to_model, star, templates, valid_cases, walsh
from production import cpu


def main():
    plan=json.loads((DEFAULT/'manifest.json').read_text())
    for n,seeds in json.loads((DEFAULT/'top_up_seeds.json').read_text()).items():
        plan['cohorts'][n]['top_up']=seeds
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    fit=bundle['fits']['1']
    x=np.asarray(json.loads((OUT/'fits.json').read_text())['fits']['1']['star']['x'])
    rows=[]
    for n in (12,15):
        cases=valid_cases(DEFAULT,n,plan)
        with np.load(OUT/f'N{n}.npz') as data:
            baseline=dict(zip(data['seeds'],data['scores'][:,0,3,0]))
        dim=1<<n
        i,j=np.triu_indices(n,1)
        masks=(1<<i)+(1<<j)
        rng=np.random.default_rng(411+n)
        for pos in rng.choice(len(cases),100,replace=False):
            _,seed=cases[pos]
            ref=load_ref(DEFAULT,n,seed)
            mat=ref['J']
            gs=np.r_[ref['gs_even'],ref['gs_even'][::-1]]
            gs*=np.sign(gs.sum())/np.sqrt(2)
            assert gs.min()>0
            scale=np.linalg.norm(mat)/np.sqrt(n)
            r,edge=covariates(ref_to_model(ref),scale,fit,bundle['edge_bounds'])
            theta=angles(x[:-3],1,scale,r,edge,fit['center'])[0]
            k,c=templates(mat)[:2]
            diagonal=cpu._zz_diag(mat+x[-3]*k+x[-2]*c,n)+x[-1]*star(mat)[0]
            u=walsh(np.exp(-1j*theta[0]*diagonal))/dim
            v=walsh(gs)/np.sqrt(dim)
            products=v*u
            if not rows or rows[-1][0]!=n:
                groups=np.asarray([[i,i+n//3,i+2*n//3] for i in range(n//3)])
                shell=cpu._shell_ops(n,groups)
                _,classes=np.unique(shell,axis=0,return_inverse=True)
            actual=abs(products@np.exp(-1j*(shell@theta[3:])))**2
            np.testing.assert_allclose(actual,baseline[seed],atol=1e-9)
            by_class=np.bincount(classes,products.real)+1j*np.bincount(classes,products.imag)
            ceiling=np.sum(abs(products))**2
            class_ceiling=np.sum(abs(by_class))**2
            assert actual<=class_ceiling+1e-10 and class_ceiling<=ceiling+1e-10
            log_coeff=walsh(np.log(gs))/dim
            # Oracle projection onto the three pair templates using exact log amplitudes.
            cols=np.column_stack([m[i,j] for m in (mat,k,c)])
            pred=cols@np.linalg.lstsq(cols,log_coeff[masks],rcond=None)[0]
            projected=np.zeros(dim)
            projected[masks]=pred
            log_state=walsh(projected)
            state=np.exp(log_state-log_state.max())
            oracle=(gs@state)**2/(state@state)
            rows.append((n,seed,actual,class_ceiling,ceiling,oracle))
    with (OUT/'shallow_structure.csv').open('w',newline='') as dst:
        writer=csv.writer(dst)
        writer.writerow(['N','seed','frozen_L1','shell_class_ceiling','full_X_phase_ceiling','oracle_cubic_jastrow'])
        writer.writerows(rows)
    for n in (12,15):
        print(n,np.mean([row[2:] for row in rows if row[0]==n],axis=0))


if __name__=='__main__':
    main()
