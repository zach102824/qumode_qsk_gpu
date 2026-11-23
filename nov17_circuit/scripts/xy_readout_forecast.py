"""Full-input readout response and finite-shot estimates for mixed X/Y symmetry."""
import argparse
import json
import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm
from scipy.special import comb
from numpy.polynomial.legendre import leggauss

from ..models.grape import controls
from ..models.observables import PAIRS, LOCAL
from ..models.readout_effects import loss_adjoint
from ..models.reconstruction import vector
from ..models.system import DEFAULT_CONFIG as CFG
from ..sequence import P
from .xy_readout_compile import DIR, MASKS
from .xz_fold_analysis import verified_scores


def settings():
    result=[('X','X'),('Z','Z')]
    for i,j in PAIRS:
        mask = [0,0]
        for site in (i,j):
            group,bit=LOCAL[site]
            mask[group]|=1<<bit
        result.append(tuple(k if k else 'X' for k in mask))
    return result


def choose_pulses():
    base=json.loads((P/'pulses'/'readout.json').read_text())
    idle={**base,'parameters':[0.]*len(base['parameters'])}
    out={'X':idle,'Z':base}
    for mask in MASKS:
        candidates=json.loads((DIR/f'mask{mask}_T48.json').read_text())
        out[mask]=max(candidates,key=lambda r: r['nominal']['correct_label'])
    return out


def effects_for_paths(record, j, scale, fractions, cutoff=24):
    """Local effect at each fixed bus path using Strang splitting."""
    h0,hc=controls(cutoff)
    rows=np.asarray(record['parameters']).reshape(-1,4)
    duration=record['value']/(2*np.pi)
    segment=duration/len(rows)
    steps=2
    dt=segment/steps
    offset=-2*np.pi*CFG['chi_bus_'+j+'_MHz']*np.diag(np.tile(np.arange(cutoff),2))
    E=np.zeros((9,2*cutoff,2*cutoff),complex)
    for k in range(2*cutoff):
        E[min(k%cutoff,8),k,k]=1
    propagator={}
    coeff_cache={}
    def advance(effect,index,bus,step):
        key=(index,bus,round(step,12))
        if key not in propagator:
            ham=2*np.pi*(h0+np.einsum('a,aij->ij',rows[index],hc))+bus*offset
            propagator[key]=expm(-1j*step*ham)
        U=propagator[key]
        step_key=round(step,12)
        if step_key not in coeff_cache:
            eta=np.exp(-step*scale/(2*CFG['T1_cavity_'+j+'_us']))
            coeff=[]
            for lost in range(cutoff):
                n=np.arange(lost,cutoff)
                a=np.sqrt(comb(n,lost)*(1-eta)**lost*eta**(n-lost))
                coeff.append((lost,np.outer(a,a)))
            T1=CFG['T1_local_'+j+'_us']
            T2=CFG['T2_local_'+j+'_us']
            coeff_cache[step_key]=(coeff,True,cutoff,np.exp(-step*scale/(2*T1)),
                                  np.exp(-step*scale*(1/T2-1/(2*T1))/2))
        args=coeff_cache[step_key]
        effect=loss_adjoint(effect,*args)
        return loss_adjoint(U.conj().T@effect@U,*args)
    # Cache the g suffix at each substep so all candidate relaxation
    # jump times reuse the same evolution after the jump.
    total=len(rows)*steps
    suffix=[None]*(total+1)
    suffix[total]=E
    for k in range(total-1,-1,-1):
        suffix[k]=advance(suffix[k+1],k//steps,0,dt)
    result=[suffix[0]]
    for fraction in fractions:
        k=min(total,int(fraction*total))
        remainder=(fraction*total-k)*dt
        effect=suffix[k]
        if k<total and remainder>1e-12:
            effect=advance(suffix[k+1],k//steps,0,dt-remainder)
            effect=advance(effect,k//steps,1,remainder)
        for idx in range(k-1,-1,-1):
            effect=advance(effect,idx//steps,1,dt)
        result.append(effect)
    for response in result:
        np.testing.assert_allclose(response.sum(axis=0),np.eye(2*cutoff),atol=2e-9)
    return np.array(result)


def simulate_outcomes(psi, banks_a, banks_b, weights):
    d=psi.shape[1]*psi.shape[2]
    samples=psi.shape[-1]
    num=len(weights)
    selected=settings()
    out=np.zeros((len(selected),9,9))
    for bus in (0,1):
        a=psi[bus].reshape(d*d,samples)
        rho=(a@a.conj().T/samples).reshape(d,d,d,d)
        # Arrange as bilinear form for Tr((E_A tensor E_B) rho).
        rho=rho.transpose(2,0,3,1).reshape(d*d,d*d)
        for k in (range(1,num) if bus else [0]):
            left={label:eff[k].reshape(9,-1)@rho for label,eff in banks_a.items()}
            for m,(x,y) in enumerate(selected):
                out[m] += weights[k]*(left[x]@banks_b[y][k].reshape(9,-1).T).real
    assert np.min(out)>-1e-6
    np.testing.assert_allclose(out.sum(axis=(1,2)),1,atol=3e-6)
    p=np.maximum(out.reshape(len(selected),81),0.)
    return p / p.sum(axis=1)[:,None]


def native_scores(J,B):
    outcomes=np.arange(81)
    a,b=outcomes//9,outcomes%9
    valid=(a<8)&(b<8)
    signs=np.empty((81,6))
    for site,(group,bit) in LOCAL.items():
        signs[:,site]=1-2*(((a,b)[group]>>bit)&1)
    parity=signs.prod(axis=1)
    local_weights=np.array([J[i,j] for i,j in PAIRS])
    z=np.array([signs[:,i]*signs[:,j] for i,j in PAIRS]).T @ local_weights
    y=np.zeros((17,81,2))
    y[0,:,1]=valid*(1+parity)
    y[0,:,0]=-B*signs.sum(axis=1)*y[0,:,1]
    y[1,:,0]=valid*z
    for k,c in enumerate(local_weights):
        y[k+2,:,0]=-c*parity*valid
    return y


def operators(J,B):
    I=np.eye(8)
    Zs=[np.diag(1-2*((np.arange(8)>>b)&1)) for b in range(3)]
    Xs=[I[np.arange(8)^(1<<b)] for b in range(3)]
    P=Zs[0]@Zs[1]@Zs[2]
    def product(a,b):
        return np.kron(vector(a),vector(b))
    W = -B*(product(sum(Zs),I)+product(I,sum(Zs))+
            product(sum(Zs)@P,P)+product(P,sum(Zs)@P))
    for i,j in PAIRS:
        ops=[I,I]
        for site in (i,j):
            group,bit=LOCAL[site]
            ops[group]=ops[group]@Xs[bit]
        a,b=ops
        # Each local anticommuting factor is anti-Hermitian. If the
        # factors are split across cavities, extract the two i factors.
        if LOCAL[i][0]!=LOCAL[j][0]:
            sym=-product(-1j*a@P,-1j*b@P)
        else:
            sym=product(a@P,b@P)
        W+=J[i,j]*(product(a,b)+sym)
    return np.stack([W,product(I,I)+product(P,P)],axis=1)


def calibrated_weights(J,B,banks_a,banks_b,reg):
    # Model calibration uses each local transmon and the shared bus in ground,
    # and an input restricted to n=0..7. Physical replay keeps the actual state.
    columns=[]
    prior=[]
    for a,b in settings():
        e,f=banks_a[a][0,:,:8,:8],banks_b[b][0,:,:8,:8]
        columns.append(np.kron(np.array([vector(o) for o in e]),
                               np.array([vector(o) for o in f])))
        prior.extend(np.outer(np.trace(e,axis1=1,axis2=2).real/8,
                              np.trace(f,axis1=1,axis2=2).real/8).ravel())
    matrix=np.concatenate(columns).T
    C=matrix.T@matrix
    C.flat[::len(C)+1]+=reg*np.maximum(prior,1e-5)
    desired=operators(J,B)
    y=cho_solve(cho_factor(C),matrix.T@desired)
    y=y.reshape(17,81,2)
    y[:,:,1]=0.
    y[0,:,1]=2*verified_scores(banks_a['X'][0,:,:8,:8])[:,1]
    return y,np.linalg.norm(matrix@y.reshape(-1,2)-desired,axis=0).tolist()


def draw(p,score,weights,shots,time_ratio=None):
    rng=np.random.default_rng(91826)
    plans=[]
    draws=np.zeros(6000)
    exact=0.
    spread=[]
    num_den=[]
    for w,prob,s in zip(weights,p,score):
        value=np.einsum('go,gok->k',prob,s)
        exact+=w*value[0]/value[1]
        num_den.append(value.tolist())
        y=s[:,:,0]-value[0]/value[1]*s[:,:,1]
        variance=(prob*y*y).sum(axis=1)-((prob*y).sum(axis=1))**2
        spread.extend(abs(w)*np.sqrt(np.maximum(variance,0))/abs(value[1]))
    spread=np.maximum(spread,1e-9)
    cost=np.repeat(np.ones(len(p)) if time_ratio is None else np.asarray(time_ratio),17)
    ratio=spread/np.sqrt(cost)
    budget=shots-(16*cost).sum()
    if budget<=0:
        raise ValueError('Insufficient shot or time budget')
    allocation=16+np.floor(budget*ratio/(ratio@cost)).astype(int)
    k=np.argmax(ratio)
    allocation[k]+=int(np.floor((shots-allocation@cost)/cost[k]+1e-10))
    for k,(w,prob,s) in enumerate(zip(weights,p,score)):
        counts=allocation[17*k:17*(k+1)]
        pair=sum(rng.multinomial(n,c,size=len(draws))@y/n for n,c,y in zip(counts,prob,s))
        ratio=np.divide(pair[:,0],pair[:,1],out=np.full(len(draws),np.nan),where=pair[:,1]>.05)
        draws+=w*ratio
        plans.append(counts.tolist())
    valid=np.isfinite(draws)
    z=draws[valid]
    return dict(exact_energy=float(exact),mean_energy=float(z.mean()),
                shot_sd=float(z.std(ddof=1)),rmse=float(np.sqrt(np.mean((z+2.6208718436846965)**2))),
                failed_batch_fraction=float(1-valid.mean()),allocation=plans,
                total_preparations=int(allocation.sum()),relative_pulse_time=float(allocation@cost),
                expected_numerator_and_denominator=num_den)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nodes',type=int,default=12)
    parser.add_argument('--snapshot',nargs='+',default=['prepared_1','prepared_2'])
    args=parser.parse_args()
    nodes,w=leggauss(args.nodes)
    times=(nodes+1)/2
    results={}
    pulses=choose_pulses()
    for label in args.snapshot:
        scale=2 if label=='prepared_2' else 1
        duration=pulses['Z']['value']/(2*np.pi)
        gamma=scale/CFG['T1_bus_us']
        q=np.exp(-duration*gamma)
        path_weights=np.r_[1.,q,(duration*gamma/2)*w*np.exp(-duration*gamma*times)]
        fractions=np.r_[1.,times]
        with np.load(DIR/f'{label}.npz') as f:
            psi=f['psi']; J=f['J'];B=float(f['B'])
        name=DIR/f'outcome_{label}_q{args.nodes}.npz'
        if name.is_file():
            with np.load(name) as cached:
                p=cached['p']
                vals={k:cached[k] for k in cached.files if k not in ('p','residual')}
                residual=json.loads(str(cached['residual']))
        else:
            pathdata=[]
            for j in 'AB':
                bank={}
                for key,r in pulses.items():
                    bank[key]=effects_for_paths(r,j,scale,fractions)
                    print('POVM',label,j,key,flush=True)
                pathdata.append(bank)
            p=simulate_outcomes(psi,*pathdata,path_weights)
            vals={'raw':native_scores(J,B)}
            residual={}
            for reg in (.0001,.003,.03,.1):
                y,r=calibrated_weights(J,B,*pathdata,reg)
                vals[f'ridge_{reg:g}']=y
                residual[f'ridge_{reg:g}']=r
            np.savez_compressed(name,p=p,residual=json.dumps(residual),**vals)
        results[label]={'single_scale':{k:draw([p],[v],[1.],8192) for k,v in vals.items()},
                        'operator_frobenius_residual':residual,
                        'bus_excited':float(abs(psi[1]).ravel().dot(abs(psi[1]).ravel())/psi.shape[-1])}
    if len(args.snapshot)==2:
        a,b=(np.load(DIR/f'outcome_{s}_q{args.nodes}.npz') for s in args.snapshot)
        weights=(1.5,-.5) if args.snapshot[1]=='prepared_fold3' else (2.,-1.)
        results['extrapolation']={k:draw([a['p'],b['p']],[a[k],b[k]],weights,8192)
                                  for k in a.files if k not in ('p','residual')}
    (DIR/f'forecast_q{args.nodes}_{"_".join(args.snapshot)}.json').write_text(json.dumps(results,indent=2)+'\n')
    print('SAVED',DIR,flush=True)


if __name__=='__main__':
    main()
