"""Estimate symmetry-verification sampling cost with ideal Pauli readout.

This is a planning forecast for additional measurement settings. It reuses
the simulated noisy states and assumes perfect measurement on each scale.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..models.observables import PAIRS
from ..sequence import ORDER, P, W


def probabilities(rho, axes):
    """Convert a spin-basis logical state to Pauli outcomes plus leakage."""
    z = np.eye(2)
    x = np.array([[1,1],[1,-1]])/np.sqrt(2)
    y = x @ np.diag([1,-1j])
    basis = np.ones((1,1),complex)
    for axis in reversed(axes):
        basis = np.kron(basis,{'X':x,'Y':y,'Z':z}[axis])
    p = np.maximum(np.diag(basis@rho@basis.conj().T).real,0)
    q = np.r_[p,max(0.,1-p.sum())]
    return q/q.sum()


def build(path, project=True, aux_flag=False):
    with np.load(path) as data:
        rho = data['ground_aux_unnormalized_rho' if aux_flag else 'rho'].astype(complex)
        n = int(round(np.sqrt(len(rho))))
        logical = [a*n+b for a in range(8) for b in range(8)]
        # Undo the physical output frame, with spin 0 at the least-significant bit.
        rho = rho[np.ix_(logical,logical)][np.ix_(np.argsort(ORDER),np.argsort(ORDER))]
        rho = W@rho@W
        J,B = data['J'],float(data['B'])
    bits = 1-2*((np.arange(64)[:,None]>>np.arange(6))&1)
    parity = bits.prod(axis=1)
    pairs = bits[:,[i for i,j in PAIRS]]*bits[:,[j for i,j in PAIRS]]
    w = np.array([J[i,j] for i,j in PAIRS])
    field = -B*bits.sum(axis=1)
    if not project:
        return [(probabilities(rho,'XXXXXX'),
                 np.c_[np.r_[field,0.], np.ones(65)]),
                (probabilities(rho,'ZZZZZZ'), np.r_[pairs@w,0.][:,None])]
    # Numerator H+HP. X/X measures both field terms and the parity denominator.
    results = [
        (probabilities(rho,'XXXXXX'), np.c_[np.r_[field*(1+parity),0.], np.r_[1+parity,0.]]),
        (probabilities(rho,'ZZZZZZ'), np.r_[pairs@w,0.][:,None]),
    ]
    for (i,j),c in zip(PAIRS,w):
        axes = ['X']*6
        axes[i]=axes[j]='Y'
        results.append((probabilities(rho,axes),np.r_[-c*parity,0.][:,None]))
    return results


def batches(groups,budget,rng,count,allocation=None):
    # Shot design fixed using known J and prior operator magnitude/variance.
    # Here variance uses simulated probabilities, as a planning forecast.
    spread = []
    for p,y in groups:
        scale = np.sqrt(np.maximum(p@(y*y)-(p@y)**2,0))
        spread.append(scale[0]+.5*scale[1] if len(scale)>1 else scale[0])
    if allocation is None:
        allocation = allocate(spread,budget)
    samples = [rng.multinomial(n,p,size=count)@y/n for (p,y),n in zip(groups,allocation)]
    numerator = sum(res[:,0] for res in samples)
    denominator = samples[0][:,1]
    exact = sum((p@y)[0] for p,y in groups)/(groups[0][0]@groups[0][1])[1]
    return numerator/denominator,allocation.tolist(),float(exact)


def allocate(spread,budget):
    if budget < 2*len(spread):
        raise ValueError('Require at least two shots per setting')
    weights = np.asarray(spread)/sum(spread)
    allocation = 2+np.floor((budget-2*len(weights))*weights).astype(int)
    allocation[np.argmax(weights)] += budget-allocation.sum()
    return allocation


def influence_allocations(groups,plan,budget):
    """Allocate across settings/scales using the ratio estimator derivative."""
    weights = []
    for weight,scale in plan:
        g = groups[scale]
        denominator = (g[0][0]@g[0][1])[1]
        energy = sum((p@y)[0] for p,y in g)/denominator
        for p,y in g:
            influence = y[:,0].copy()
            if y.shape[1]>1:
                influence -= energy*y[:,1]
            variance = p@(influence**2)-(p@influence)**2
            weights.append(abs(weight)*np.sqrt(max(0.,variance))/denominator)
    return np.split(allocate(weights,budget),len(plan))


def run(directory,shots):
    rng=np.random.default_rng(172321)
    groups = {project:{s:build(directory/f'L1_{s}.npz',project) for s in ('1','1.5','2')}
              for project in (False,True)}
    ref = -2.6208718436846965
    results={}
    linear = [(3.,'1',round(.6*shots)),(-2.,'1.5',shots-round(.6*shots))]
    wide = [(2.,'1',round(2*shots/3)),(-1.,'2',shots-round(2*shots/3))]
    for name,project,plan in [('two_settings',False,[(1.,'1',shots)]),
                              ('two_settings_plus_zne',False,linear),
                              ('two_settings_plus_zne_wide',False,wide),
                              ('symmetry_only',True,[(1.,'1',shots)]),
                              ('symmetry_plus_zne',True,linear),
                              ('symmetry_plus_zne_wide',True,wide)]:
        combined = np.zeros(4000)
        exact = 0.
        counts = {}
        for weight,scale,budget in plan:
            draws,allocation,v = batches(groups[project][scale],budget,rng,len(combined))
            combined += weight*draws
            exact += weight*v
            counts[scale]=allocation
        results[name] = dict(exact_energy=exact,mean_energy=float(combined.mean()),
                             shot_sd=float(combined.std(ddof=1)),counts=counts,
                             rmse_vs_ideal=float(np.sqrt(np.mean((combined-ref)**2))))
    for label,plan in [('symmetry_zne_optimized_narrow',[(3.,'1'),(-2.,'1.5')]),
                       ('symmetry_zne_optimized_wide',[(2.,'1'),(-1.,'2')])]:
        allocated = influence_allocations(groups[True],plan,shots)
        combined = np.zeros(4000)
        exact = 0.
        counts = {}
        for (weight,scale),n in zip(plan,allocated):
            draws,ns,v = batches(groups[True][scale],int(n.sum()),rng,len(combined),n)
            combined += weight*draws
            exact += weight*v
            counts[scale] = ns
        results[label] = dict(exact_energy=exact,mean_energy=float(combined.mean()),
                              shot_sd=float(combined.std(ddof=1)),counts=counts,
                              rmse_vs_ideal=float(np.sqrt(np.mean((combined-ref)**2))))
    herald_paths = {scale:directory/'echo'/f'{name}_heralding.npz'
                    for scale,name in [('1','nominal'),('2','double')]}
    if all(path.exists() for path in herald_paths.values()):
        flagged = {s:build(path,aux_flag=True) for s,path in herald_paths.items()}
        for label,plan in [('symmetry_aux_flag',[(1.,'1')]),
                           ('symmetry_aux_flag_zne',[(2.,'1'),(-1.,'2')])]:
            allocated = influence_allocations(flagged,plan,shots)
            combined = np.zeros(4000)
            exact = 0.
            counts = {}
            for (weight,scale),n in zip(plan,allocated):
                draws,ns,v = batches(flagged[scale],int(n.sum()),rng,len(combined),n)
                combined += weight*draws
                exact += weight*v
                counts[scale] = ns
            results[label] = dict(exact_energy=exact,mean_energy=float(combined.mean()),
                                  shot_sd=float(combined.std(ddof=1)),counts=counts,
                                  rmse_vs_ideal=float(np.sqrt(np.mean((combined-ref)**2))))
    profile=json.loads((directory/'parity_mitigation.json').read_text())
    np.testing.assert_allclose(results['symmetry_only']['exact_energy'],
                               profile['1']['logical_plus_parity']['energy'],atol=1e-10)
    print(json.dumps(results,indent=2))
    output = directory/'echo'
    output.mkdir(exist_ok=True)
    (output/'symmetry_shots_optimized.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=P/'results'/'noise_sweep')
    parser.add_argument('--shots',type=int,default=8192)
    args=parser.parse_args()
    run(args.directory,args.shots)
