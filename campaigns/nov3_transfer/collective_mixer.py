"""Six-spin fit and paired shallow-circuit comparison for collective X mixers."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache

from field_star import OUT, objective, star, training_data
from fixed_pulse_profile import linked_cubic, optimize
from layer_cost_structure import PROFILE
from production import DEFAULT, angles, covariates, cpu, np, write_json
from field_star import walsh

FITS = OUT/'collective_mixer_fits.json'
MODES = ('triples','average','additive')
TRAIN_WEIGHTS = np.array([2.,4.,6.])


def averaged(w,n):
    # Expected triple-shell coefficients over all partitions into triples.
    return np.stack([w,w*(w-1)/(n-1),w*(w-1)*(w-2)/(3*(n-1)*(n-2))],axis=-1)


@lru_cache(None)
def shells(n,mode):
    if mode=='triples':
        groups=np.arange(n).reshape(3,-1).T
        return cpu._shell_ops(n,groups)
    w=np.fromiter((i.bit_count() for i in range(1<<n)),float,count=1<<n)
    if mode=='average':
        return averaged(w,n)@np.linalg.inv(averaged(TRAIN_WEIGHTS,6))
    # Interpolate untrained odd weights (unoccupied). Beyond the training sectors
    # each additional flipped pair adds the learned two-flip phase.
    base=np.maximum(0.,1.-abs(w[:,None]-TRAIN_WEIGHTS)/2)
    high=w>6
    base[high]=np.c_[(w[high]-6)/2,np.zeros(high.sum()),np.ones(high.sum())]
    return base


def original(depth,profiles):
    entry=profiles[str(depth)]['fixed']
    q=np.asarray(entry['q'][0])
    return np.r_[q[0],0.,0.,entry['controls'],q[1:]/q[0]]


def train():
    profiles=json.loads(PROFILE.read_text())
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    models,powers=training_data(json.loads((DEFAULT/'manifest.json').read_text()))
    features=np.stack([[p[0],cpu._zz_diag(linked_cubic(m.J),6),star(m.J)[0]]
                       for p,m in zip(powers,models)])
    collective=list(models)
    collective[0]=copy(models[0])
    collective[0].shell=shells(6,'average')
    np.testing.assert_allclose(collective[0].shell[::1][[0,3,15,63]],np.vstack([np.zeros(3),np.eye(3)]),atol=1e-12)
    fits={}
    for d in (1,2):
        prior=original(d,profiles)
        baseline=objective(d,features,models,bundle)
        np.testing.assert_allclose(1-baseline(prior)[0],profiles[str(d)]['fixed']['training_F'],atol=2e-10)
        loss=objective(d,features,collective,bundle)
        init=prior.copy()
        init[3:3+3*d]=(prior[3:3+3*d].reshape(d,3)@averaged(TRAIN_WEIGHTS,6).T).ravel()
        rng=np.random.default_rng(8414+d)
        direction=rng.normal(size=len(init))
        fd=(loss(init+1e-6*direction)[0]-loss(init-1e-6*direction)[0])/2e-6
        np.testing.assert_allclose(loss(init)[1]@direction,fd,atol=4e-7)
        starts=[init,init+.25*rng.standard_normal(len(init)),init+.75*rng.standard_normal(len(init))]
        if d==2:
            # Explore a separate basin by inserting the L=1 mixer, then a weaker mixer.
            shallow=np.array(fits['1']['collective'])
            embed=init.copy()
            embed[0]=.7*shallow[0]
            embed[-3:]=shallow[-3:]
            embed[3:6]=np.array([-.5,-1.,-1.5])*np.sign(shallow[0])
            embed[6:9]=shallow[3:6]
            starts.append(embed)
        attempts=[optimize(loss,s) for s in starts]
        best=min(attempts,key=lambda p:loss(p)[0])
        fits[str(d)]={'triples':prior.tolist(),'collective':best.tolist(),'training_F':1-loss(best)[0],
                      'training_all':[1-loss(p)[0] for p in attempts]}
        print('fit',d,fits[str(d)]['training_F'],flush=True)
    write_json(FITS,fits)


def score_shard(n,indices):
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    fits=json.loads(FITS.read_text())
    with np.load(OUT/f'learned_cost_N{n}.npz') as ref:
        seeds=ref['seeds'][indices]
        scores=ref['scores'][indices]
        names=ref['names'].tolist()
    pair=np.triu_indices(n,1)
    masks=(1<<pair[0])+(1<<pair[1])
    rows=[]
    for i,seed in enumerate(seeds):
        with np.load(DEFAULT/'references'/f'N{n}'/f'{seed}.npz') as saved:
            j,field,half=saved['J'],float(saved['B']),saved['gs_even']
        gs=np.r_[half,half[::-1]]/np.sqrt(2)
        norm=np.linalg.norm(j)
        scale=norm/np.sqrt(n)
        k=j@j
        np.fill_diagonal(k,0)
        k*=norm/np.linalg.norm(k)
        c=linked_cubic(j)
        sd=star(j)[0]
        # Walsh of sparse coupling coefficients exactly produces the ZZ diagonal.
        for d in (1,2):
            rule=bundle['fits'][str(d)]
            m=type('Hamiltonian',(),{'J':j,'b':field})()
            r,edge=covariates(m,scale,rule,bundle['edge_bounds'])
            vals=[]
            for mode in MODES:
                x=np.asarray(fits[str(d)]['triples' if mode=='triples' else 'collective'])
                theta=angles(x[:-3],d,scale,r,edge,rule['center'])[0]
                weights=np.zeros(1<<n)
                weights[masks]=(j+x[-3]*k+x[-2]*c)[pair]
                phase=np.exp(-1j*theta[0]*(walsh(weights)+x[-1]*sd))
                state=np.full(len(gs),1/np.sqrt(len(gs)),dtype=complex)
                for beta in theta[3:].reshape(d,3):
                    state=cpu.walsh(state*phase,n)
                    state=cpu.walsh(state*np.exp(-1j*(shells(n,mode)@beta)),n)
                vals.append(abs(state@gs)**2)
            ref_f=scores[i,names.index(f'L{d}_fixed')]
            np.testing.assert_allclose(ref_f,vals[0],atol=3e-9,rtol=0.)
            rows.append((n,int(seed),d,*vals))
    return rows


def score(count):
    jobs=[]
    for n in (12,15):
        with np.load(OUT/f'learned_cost_N{n}.npz') as record:
            length=len(record['seeds'])
        indices=np.sort(np.random.default_rng(914318+n).choice(length,count,replace=False))
        jobs.extend((n,a) for a in np.array_split(indices,6))
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(score_shard,*job) for job in jobs]
        rows=[r for result in futures for r in result.result()]
    with (OUT/'collective_mixer_cases.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['N','seed','depth',*MODES])
        writer.writerows(rows)
    with (OUT/'collective_mixer_summary.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['N','depth','mode','cases','F_pct','gain_pp','lo95','hi95'])
        for n in (12,15):
            for d in (1,2):
                data=100*np.array([row[3:] for row in rows if row[0]==n and row[2]==d])
                draws=np.random.default_rng(99471+n+d).integers(len(data),size=(4000,len(data)))
                for k,mode in enumerate(MODES):
                    diff=data[:,k]-data[:,0]
                    row=[n,d,mode,len(data),data[:,k].mean(),diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])]
                    writer.writerow(row)
                    print(row,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,default=1000)
    parser.add_argument('--score-only',action='store_true')
    args=parser.parse_args()
    if not args.score_only:
        train()
    score(args.count)
