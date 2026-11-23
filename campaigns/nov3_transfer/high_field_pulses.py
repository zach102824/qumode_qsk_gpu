"""Check the weak-coupling order of analytic global-X pulse sequences against ED."""
import csv
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, hadamard
from scipy.optimize import brentq


def two_block_angles(ratio):
    # Choose the branch yielding a positive real two-step-chain amplitude.
    cosine = -(1 + 2 * ratio + ratio**3) / (ratio + 3 * ratio**2)
    u = np.exp(-1j * np.arccos(cosine))
    total = u + ratio
    theta_first = -np.angle(u) / 2
    theta_last = (np.pi / 2 + np.angle(total)) / 2
    return 1 / abs(total), theta_first, theta_last


def analytic_sequences():
    ratio = brentq(lambda r: 7*r**3 - 9*r**2 - 9*r + 3, 1.5, 2.)
    scale, first, last = two_block_angles(ratio)
    three_scale, three_first, three_last = two_block_angles(2.)
    return {
        'one_fixed_corrected': ([1.], [np.pi/4], -2.),
        'two_fixed_corrected': ([1/np.sqrt(3)]*2, [np.pi/6]*2, -5/3),
        'two_free_J_only': ([scale,ratio*scale], [first,last], 0.),
        'three_fixed_corrected': ([three_scale]*3, [three_first,0.,three_last],
                                  np.sqrt(21)/3-2.),
    }


def check_one_instance(n, seed):
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.normal(size=(n,n)),1)
    j = upper + upper.T
    j /= np.linalg.norm(j) / np.sqrt(n)
    k = j @ j
    np.fill_diagonal(k,0.)
    dim = 2**n
    weight = np.array([idx.bit_count() for idx in range(dim)])
    z = 1 - 2*((np.arange(dim)[:,None] >> np.arange(n)) & 1)
    v = np.einsum('si,ij,sj->s',z,j,z)/2
    v2 = np.einsum('si,ij,sj->s',z,k,z)/2
    had = hadamard(dim)/np.sqrt(dim)
    result = []
    for x in (.08,.04,.02,.01,.005,.0025):
        # x=lambda/(4B). The constant -NB may be omitted from H/B.
        _, eigenvectors = eigh(np.diag(2.*weight) + 4*x*((had*v)@had),subset_by_index=(0,0))
        gs = eigenvectors[:,0]
        for label,(multipliers,angles,correction) in analytic_sequences().items():
            state = np.zeros(dim,complex)
            state[0] = 1.
            for multiplier,theta in zip(multipliers,angles):
                state = had @ (np.exp(-1j*x*multiplier*(v+x*correction*v2))*(had@state))
                state *= np.exp(-1j*theta*weight)
            residual = state - gs*np.vdot(gs,state)
            infidelity = np.vdot(residual,residual).real
            np.testing.assert_allclose(np.linalg.norm(state),1.,atol=1e-13,rtol=0.)
            result.append((n,seed,x,label,infidelity))
    return result


def weak_field_check():
    path = Path(__file__).resolve().parents[2]/'runs/nov3_field_star/high_field_pulses.csv'
    rows = [row for n in (6,8) for seed in (27,184,522) for row in check_one_instance(n,seed)]
    with path.open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('N','seed','x','sequence','infidelity'))
        writer.writerows(rows)
    for label in analytic_sequences():
        for n in (6,8):
            means = [np.mean([r[4] for r in rows if r[0]==n and r[3]==label and r[2]==x])
                     for x in (.005,.0025)]
            print(label,n,np.log2(means[0]/means[1]),means,flush=True)


def entropy_peak_check():
    from production import DEFAULT, cpu

    root = DEFAULT.parent/'nov3_field_star'
    rows = []
    for n in (12,15):
        weight = np.array([idx.bit_count() for idx in range(2**n)])
        i,j = np.triu_indices(n,1)
        masks = (1<<i)+(1<<j)
        sequences = analytic_sequences()
        with np.load(root/f'learned_cost_N{n}.npz') as stored:
            rng = np.random.default_rng(4119+n)
            ids = rng.choice(len(stored['seeds']),128,replace=False)
            cases = stored['seeds'][ids]
            matched = stored['scores'][ids,stored['names'].tolist().index('L3_fixed')]
        for seed,baseline in zip(cases,matched):
            with np.load(DEFAULT/'references'/f'N{n}'/f'{seed}.npz') as ref:
                assert ref['valid_peak']
                mat,field,gs = ref['J'],float(ref['B']),ref['gs_even']
            x=1/(4*field)
            gs=np.r_[gs,gs[::-1]]/np.sqrt(2.)
            phase_diags=[]
            for couplings in (mat,mat@mat):
                coeff=np.zeros(2**n)
                coeff[masks]=couplings[i,j]
                phase_diags.append(np.sqrt(2**n)*cpu.walsh(coeff,n))
            v,k=phase_diags
            for name,(multipliers,angles,correction) in sequences.items():
                state=np.full(2**n,2**(-n/2),dtype=complex)
                for mul,theta in zip(multipliers,angles):
                    state*=np.exp(-1j*x*mul*(v+correction*x*k))
                    if theta:
                        state=cpu.walsh(state,n)*np.exp(-1j*theta*weight)
                        state=cpu.walsh(state,n)
                np.testing.assert_allclose(np.linalg.norm(state),1.,atol=2e-12,rtol=0.)
                rows.append((n,seed,field/np.sqrt((mat*mat).sum()/n),name,abs(gs@state)**2,baseline))
    with (root/'high_field_pulses_at_peak.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(('N','seed','B_over_sJ','sequence','F','matched_trained_L3_F'))
        writer.writerows(rows)
    for n in (12,15):
        for name in analytic_sequences():
            vals=np.array([r[4:] for r in rows if r[0]==n and r[3]==name])
            print(n,name,len(vals),vals.mean(axis=0),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('weak','peak'),default='weak',nargs='?')
    if parser.parse_args().mode=='peak':
        entropy_peak_check()
    else:
        weak_field_check()
