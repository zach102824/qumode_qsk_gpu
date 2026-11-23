"""Use the second-order diagonal shift and resonant exchange variance as X-mixer features."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from scipy.linalg import hadamard
from fixed_pulse_profile import linked_cubic, optimize
from field_star import OUT, star, training_data, walsh
from layer_cost_structure import PROFILE
from production import DEFAULT, covariates, cpu, np, write_json

def output(mixer,artifact):
    prefix='virtual_shift_mixer' if mixer=='both' else f'virtual_shift_{mixer}_mixer'
    return OUT/f'{prefix}_{artifact}'


@lru_cache(None)
def occupations(n):
    return ((np.arange(1<<n)[:,None]>>np.arange(n)[None,:])&1).astype(float)


def features(j,mixer):
    weight=occupations(len(j))
    w=weight.sum(axis=1)
    j2=j*j
    local=np.sum(j2,axis=1)
    sigma2=local.mean()
    weighted=weight@(local/sigma2)
    # R = sum_{i<j} J_ij^2 [n_i+n_j-2 n_i n_j]. The last
    # feature is the equivalent occupancy-pair sum 2 sum J^2 n_i n_j / sigma^2.
    exchange=(local.sum()/2-cpu._zz_diag(j2,len(j)))/(2*sigma2)
    cols=np.column_stack((w,weighted-w,weighted-exchange))
    if mixer in ('sites','linear'):
        cols[:,2]=0.
    if mixer in ('pairs','linear'):
        cols[:,1]=0.
    return cols


def fit_loss(depth,diags,shells,gs,fields,edges,center):
    h=hadamard(64).astype(complex)/8
    def loss(x):
        q=x[:4]
        beta=x[4:4+3*depth].reshape(depth,3)
        gslope=x[4+3*depth]
        mslopes=x[5+3*depth:-1]
        field=fields*np.exp(x[-1]*edges)
        delta=field-center
        alpha=1+delta*gslope
        gen=np.einsum('stk,t->sk',diags,q)
        cphase=np.exp(-1j*alpha[:,None]*gen)
        psi=np.full(gs.shape,.125+0j)
        cache=[]
        for l in range(depth):
            raw=np.einsum('stk,k->st',shells,beta[l])
            factor=1+delta*mslopes[l]
            phase=np.exp(-1j*factor[:,None]*raw)
            a=psi*cphase
            b=(a@h)*phase
            cache.append((a,b,phase,raw,factor))
            psi=b@h
        overlap=(psi*gs).sum(axis=1)
        adj=-overlap[:,None]*gs
        grad=np.zeros_like(x)
        ddelta=np.zeros_like(delta)
        for l in reversed(range(depth)):
            a,b,mphase,raw,factor=cache[l]
            adj=adj@h
            db=2*(adj.conj()*b).imag
            grad[4+3*l:7+3*l]=np.einsum('st,stk->k',factor[:,None]*db,shells)/len(gs)
            response=(db*raw).sum(axis=1)
            grad[5+3*depth+l]=(response*delta).mean()
            ddelta+=response*mslopes[l]
            adj=(adj*mphase.conj())@h
            da=2*(adj.conj()*a).imag
            grad[:4]+=np.einsum('st,skt->k',alpha[:,None]*da,diags)/len(gs)
            response=(da*gen).sum(axis=1)
            grad[4+3*depth]+=(response*delta).mean()
            ddelta+=response*gslope
            adj*=cphase.conj()
        grad[-1]=(ddelta*field*edges).mean()
        return 1-(abs(overlap)**2).mean(),grad
    return loss


def depths(mixer):
    return (1,2,3) if mixer in ('both','sites') else (1,2)


def train(mixer):
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    profiles=json.loads(PROFILE.read_text())
    models,powers=training_data(json.loads((DEFAULT/'manifest.json').read_text()))
    diags=np.array([[m.diags[0],p[0],cpu._zz_diag(linked_cubic(m.J),6),star(m.J)[0]]
                    for m,p in zip(models,powers)])
    gs=np.stack([m.gs.real for m in models])
    shells=np.stack([features(m.J,mixer) for m in models])
    path=output(mixer,'fits.json')
    fits=json.loads(path.read_text()) if path.exists() else {}
    for d in depths(mixer):
        if str(d) in fits:
            continue
        rule=bundle['fits'][str(d)]
        r,edge=np.array([covariates(m,1,rule,bundle['edge_bounds']) for m in models]).T
        src=profiles[str(d)]['fixed']
        init=np.r_[src['q'][0],src['controls']]
        old=fit_loss(d,diags,np.stack([m.shell for m in models]),gs,r,edge,rule['center'])
        np.testing.assert_allclose(1-old(init)[0],src['training_F'],atol=1e-9)
        loss=fit_loss(d,diags,shells,gs,r,edge,rule['center'])
        init[4:4+3*d].reshape(d,3)[:,1:]=0
        rng=np.random.default_rng(99871+d)
        direction=rng.standard_normal(len(init))
        fd=(loss(init+1e-6*direction)[0]-loss(init-1e-6*direction)[0])/2e-6
        np.testing.assert_allclose(fd,loss(init)[1]@direction,atol=3e-7)
        starts=[init,init+.08*rng.standard_normal(len(init)),init+.24*rng.standard_normal(len(init))]
        if d==2:
            other=init.copy()
            first=np.array(fits['1']['x'])
            other[:4]=first[:4]*.75
            other[7:10]=first[4:7]
            starts.append(other)
        if d==3:
            two=np.array(fits['2']['x'])
            other=init.copy()
            other[:4]=two[:4]*.75
            other[4:7]=two[4:7]
            other[7:10]=two[4:7]*.5
            other[10:13]=two[7:10]
            starts.append(other)
        attempts=[optimize(loss,x) for x in starts]
        best=min(attempts,key=lambda x:loss(x)[0])
        fits[str(d)]={'x':best.tolist(),'training_F':1-loss(best)[0],
                      'training_all':[1-loss(x)[0] for x in attempts]}
        print('shift trained',d,fits[str(d)]['training_F'],flush=True)
    write_json(output(mixer,'fits.json'),fits)


def score_shard(n,indices,mixer):
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    fits=json.loads(output(mixer,'fits.json').read_text())
    with np.load(OUT/f'learned_cost_N{n}.npz') as archive:
        seeds=archive['seeds'][indices]
        baselines=archive['scores'][indices][:,[archive['names'].tolist().index(f'L{d}_fixed') for d in depths(mixer)]]
    pairs=np.triu_indices(n,1)
    masks=(1<<pairs[0])+(1<<pairs[1])
    rows=[]
    for ii,seed in enumerate(seeds):
        with np.load(DEFAULT/'references'/f'N{n}'/f'{seed}.npz') as saved:
            j,b,half=saved['J'],float(saved['B']),saved['gs_even']
        gs=np.r_[half,half[::-1]]/np.sqrt(2)
        scale=np.linalg.norm(j)/np.sqrt(n)
        k=j@j
        np.fill_diagonal(k,0.)
        k*=np.linalg.norm(j)/np.linalg.norm(k)
        c=linked_cubic(j)
        sd=star(j)[0]
        shell=features(j,mixer)
        for d in depths(mixer):
            rule=bundle['fits'][str(d)]
            model=type('Reference',(),{'J':j,'b':b})()
            r,edge=covariates(model,scale,rule,bundle['edge_bounds'])
            x=np.array(fits[str(d)]['x'])
            delta=r*np.exp(x[-1]*edge)-rule['center']
            weights=np.zeros(1<<n)
            weights[masks]=(x[0]*j+x[1]*k+x[2]*c)[pairs]
            phase=np.exp(-1j*(walsh(weights)+x[3]*sd)*(1+x[4+3*d]*delta)/scale)
            psi=np.full(len(gs),1/np.sqrt(len(gs)),dtype=complex)
            for l,beta in enumerate(x[4:4+3*d].reshape(d,3)):
                psi=cpu.walsh(psi*phase,n)
                psi=cpu.walsh(psi*np.exp(-1j*(shell@beta)*(1+delta*x[5+3*d+l])),n)
            rows.append((n,int(seed),d,abs(psi@gs)**2,baselines[ii,d-1]))
    return rows


def score(count,mixer):
    jobs=[]
    for n in (12,15):
        with np.load(OUT/f'learned_cost_N{n}.npz') as record:
            total=len(record['seeds'])
        indices=np.sort(np.random.default_rng(914318+n).choice(total,count,replace=False))
        jobs.extend((n,sub) for sub in np.array_split(indices,6))
    with ProcessPoolExecutor(6) as pool:
        futures=[pool.submit(score_shard,*job,mixer) for job in jobs]
        rows=[row for future in futures for row in future.result()]
    with output(mixer,'cases.csv').open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['N','seed','depth','virtual_F','triples_F'])
        w.writerows(rows)
    with output(mixer,'summary.csv').open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['N','depth','count','virtual_F_pct','triples_F_pct','gain_pp','lo95','hi95'])
        for n in (12,15):
            for d in depths(mixer):
                scores=100*np.array([r[3:] for r in rows if r[0]==n and r[2]==d])
                diff=scores[:,0]-scores[:,1]
                draws=np.random.default_rng(6814+n+d).integers(len(scores),size=(4000,len(scores)))
                row=[n,d,len(scores),*scores.mean(0),diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])]
                w.writerow(row)
                print(row,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,default=1000)
    parser.add_argument('--mixer',choices=('both','sites','pairs','linear'),default='both')
    args=parser.parse_args()
    train(args.mixer)
    score(args.count,args.mixer)
