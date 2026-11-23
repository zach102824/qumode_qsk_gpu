"""Test the X-basis phase of virtual two-flip paths using six-spin training."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import repeat

from layer_cost_structure import PROFILE, test_seeds
from fixed_pulse_profile import linked_cubic, optimize
from field_star import OUT, star, training_data
from production import DEFAULT, angles, covariates, cpu, load_ref, np, ref_to_model, write_json
from scipy.linalg import hadamard


@lru_cache(None)
def occupations(n):
    return ((np.arange(1<<n)[:,None] >> np.arange(n)) & 1).astype(float)


def phase_features(j, field):
    """Bounded pair phase and its bond-weighted least-squares local approximation."""
    n=len(j)
    paths=j@j
    phi=np.arctan2(j*paths,4*field*j*j)
    np.fill_diagonal(phi,0.)
    weights=j*j
    local=np.linalg.lstsq(np.diag(weights.sum(1))+weights,(weights*phi).sum(1),rcond=None)[0]
    bits=occupations(n)
    # n_i n_j = (1-X_i-X_j+X_i X_j)/4 on the mixer eigenbasis.
    pair=(cpu._zz_diag(phi,n)-phi.sum()/2+2*bits@phi.sum(1))/4
    return bits@local,pair


def loss_function(d, diags, gs, shells, fields, edges, center):
    h=hadamard(64).astype(complex)/8
    def loss(x):
        q=x[:4]
        mix=x[4:4+4*d].reshape(d,4)
        gamma_slope=x[4+4*d]
        slopes=x[5+4*d:-1]
        field=fields*np.exp(x[-1]*edges)
        delta=field-center
        diag=np.einsum('stk,t->sk',diags,q)
        scale=1+gamma_slope*delta
        phase=np.exp(-1j*scale[:,None]*diag)
        v=np.full(gs.shape,.125+0j)
        seen=[]
        for ell in range(d):
            shell_angle=np.einsum('skt,t->sk',shells,mix[ell])
            rot=np.exp(-1j*(1+slopes[ell]*delta[:,None])*shell_angle)
            a=v*phase
            c=(a@h)*rot
            v=c@h
            seen.append((a,c,rot))
        overlap=(v*gs).sum(1)
        adj=-overlap[:,None]*gs
        dq=np.zeros(4)
        dm=np.empty_like(mix)
        ds=np.empty(d)
        dg=0.
        dd=np.zeros_like(delta)
        for ell in reversed(range(d)):
            a,c,rot=seen[ell]
            adj=adj@h
            db=np.einsum('sk,skt->st',2*(adj.conj()*c).imag,shells)
            response=db@mix[ell]
            dm[ell]=((1+slopes[ell]*delta[:,None])*db).mean(0)
            ds[ell]=(response*delta).mean()
            dd+=response*slopes[ell]
            adj=(adj*rot.conj())@h
            da=2*(adj.conj()*a).imag
            dq+=np.einsum('sk,stk->t',da*scale[:,None],diags)/len(gs)
            response=(da*diag).sum(1)
            dg+=(response*delta).mean()
            dd+=response*gamma_slope
            adj*=phase.conj()
        return 1-(abs(overlap)**2).mean(),np.r_[dq,dm.ravel(),dg,ds,(dd*field*edges).mean()]
    return loss


def train():
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    old=json.loads(PROFILE.read_text())
    models,powers=training_data(json.loads((DEFAULT/'manifest.json').read_text()))
    gs=np.stack([m.gs.real for m in models])
    diags=np.stack([[m.diags[0],p[0],cpu._zz_diag(linked_cubic(m.J),6),star(m.J)[0]]
                    for m,p in zip(models,powers)])
    local,pair=zip(*(phase_features(m.J,m.b) for m in models))
    rng=np.random.default_rng(5932)
    fits={}
    for d in (1,2):
        ref=bundle['fits'][str(d)]
        fields,edges=np.array([covariates(m,1.,ref,bundle['edge_bounds']) for m in models]).T
        base=old[str(d)]['fixed']
        ctrl=np.asarray(base['controls'])
        mix=np.column_stack((ctrl[:3*d].reshape(d,3),np.zeros(d))).ravel()
        x0=np.r_[base['q'][0],mix,ctrl[3*d:]]
        for kind,feature in [('local',local),('pair',pair)]:
            sh=np.stack([np.column_stack((m.shell,f)) for m,f in zip(models,feature)])
            obj=loss_function(d,diags,gs,sh,fields,edges,ref['center'])
            np.testing.assert_allclose(1-obj(x0)[0],base['training_F'],atol=2e-10,rtol=0)
            direction=rng.normal(size=len(x0))
            numeric=(obj(x0+1e-6*direction)[0]-obj(x0-1e-6*direction)[0])/2e-6
            np.testing.assert_allclose(numeric,obj(x0)[1]@direction,atol=4e-7,rtol=1e-6)
            starts=[x0,x0+.055*rng.normal(size=len(x0)),x0+.14*rng.normal(size=len(x0))]
            x=min((optimize(obj,x) for x in starts),key=lambda z:obj(z)[0])
            fits[f'{d}_{kind}']=dict(x=x.tolist(),train_F=1-obj(x)[0])
        fits[f'{d}_baseline']=dict(x=x0.tolist(),train_F=base['training_F'])
    return fits


def score_chunk(n,seeds,fits,bundle):
    bits=occupations(n)
    shell=cpu._shell_ops(n,np.arange(n).reshape(3,-1).T)
    rows=[]
    for seed in seeds:
        ref=load_ref(DEFAULT,n,int(seed))
        j=ref['J']
        scale=np.linalg.norm(j)/np.sqrt(n)
        k2=j@j
        np.fill_diagonal(k2,0)
        k2*=np.linalg.norm(j)/np.linalg.norm(k2)
        diags=np.stack([*(cpu._zz_diag(m,n) for m in (j,k2,linked_cubic(j))),star(j)[0]])
        loc,pair=phase_features(j,float(ref['B']))
        gs=np.r_[ref['gs_even'],ref['gs_even'][::-1]]/np.sqrt(2.)
        scores=[]
        for name,fit in fits.items():
            size,kind=name.split('_')
            d=int(size)
            x=np.array(fit['x'])
            rule=bundle['fits'][size]
            r,edge=covariates(ref_to_model(ref),scale,rule,bundle['edge_bounds'])
            delta=r*np.exp(x[-1]*edge)-rule['center']
            pulse=np.exp(-1j*((1+x[4+4*d]*delta)/scale)*(x[:4]@diags))
            v=np.full(len(bits),1/np.sqrt(len(bits)),complex)
            for ell,mix in enumerate(x[4:4+4*d].reshape(d,4)):
                v*=pulse
                cpu.walsh_inplace_c(v,n)
                angle=shell@mix[:3]+mix[3]*(pair if kind=='pair' else loc)
                v*=np.exp(-1j*(1+x[5+4*d+ell]*delta)*angle)
                cpu.walsh_inplace_c(v,n)
            scores.append(abs(v@gs)**2)
        rows.append(scores)
    return np.array(rows)


def main():
    fits=train()
    write_json(OUT/'pair_phase_fits.json',fits)
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    output=[]
    names=list(fits)
    with ProcessPoolExecutor(6) as pool:
        for n in (12,15):
            seeds=test_seeds(n)
            scores=np.concatenate(list(pool.map(score_chunk,repeat(n),np.array_split(seeds,18),
                                                repeat(fits),repeat(bundle))))
            with np.load(OUT/f'learned_cost_N{n}.npz') as ref:
                np.testing.assert_array_equal(seeds,ref['seeds'])
                for d in (1,2):
                    np.testing.assert_allclose(scores[:,names.index(f'{d}_baseline')],
                        ref['scores'][:,ref['names'].tolist().index(f'L{d}_fixed')],atol=1e-8,rtol=0)
            np.savez(OUT/f'pair_phase_N{n}.npz',scores=scores,seeds=seeds,names=names)
            draws=np.random.default_rng(901+n).integers(len(seeds),size=(4000,len(seeds)))
            for i,name in enumerate(names):
                delta=100*(scores[:,i]-scores[:,names.index(name.split('_')[0]+'_baseline')])
                output.append([n,name,len(seeds),100*scores[:,i].mean(),delta.mean(),
                               *np.quantile(delta[draws].mean(1),[.025,.975])])
            print('Scored',n,flush=True)
    with (OUT/'pair_phase_summary.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['N','model','cases','mean_F_pct','gain_pp','lo95','hi95'])
        w.writerows(output)


if __name__=='__main__':
    main()
