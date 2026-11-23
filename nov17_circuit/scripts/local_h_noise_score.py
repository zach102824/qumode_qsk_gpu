"""Rank existing coherent-H pulses by noisy local gate fidelity."""
import json

import numpy as np
from scipy.linalg import expm
from scipy.special import comb

from ..models.grape import W, controls
from ..models.readout_effects import loss_adjoint
from ..models.system import DEFAULT_CONFIG as CFG
from ..sequence import P


def score(record, cutoff=24, max_step=.02, detuning_MHz=0.):
    d = len(W)
    target = np.zeros((2*cutoff,d),complex)
    target[:d] = W
    outer = np.einsum('ai,bj->ijab',target,target.conj())
    # Include both output-auxiliary sectors in the gate score for the cavity.
    cavity = outer.copy()
    cavity[:,:,cutoff:,cutoff:] = outer[:,:,:cutoff,:cutoff]
    matrices = np.concatenate([outer.reshape(d*d,2*cutoff,2*cutoff),
                               cavity.reshape(d*d,2*cutoff,2*cutoff)])
    rows = np.array(record['parameters']).reshape(-1,4)
    duration = float(record['duration_us'])
    repeats = int(np.ceil(duration/len(rows)/max_step))
    dt = duration/len(rows)/repeats
    h0,hc = controls(cutoff)
    h0 += detuning_MHz*np.diag(np.r_[np.zeros(cutoff),np.ones(cutoff)])
    echo_bins = set(record.get('echo_after_bins', []))
    t1,t2 = CFG['T1_local_A_us'],CFG['T2_local_A_us']
    eta = np.exp(-dt/(2*CFG['T1_cavity_A_us']))
    coeff = []
    for lost in range(cutoff):
        n = np.arange(lost,cutoff)
        a = np.sqrt(comb(n,lost)*(1-eta)**lost*eta**(n-lost))
        coeff.append((lost,np.outer(a,a)))
    args = (coeff,True,cutoff,np.exp(-dt/(2*t1)),np.exp(-(1/t2-1/(2*t1))*dt/2))
    for k in range(len(rows),0,-1):
        row = rows[k-1]
        if k in echo_bins:
            matrices = np.roll(matrices,(cutoff,cutoff),axis=(1,2))
        U = expm(-2j*np.pi*dt*(h0+np.einsum('k,kij->ij',row,hc)))
        for _ in range(repeats):
            matrices = loss_adjoint(matrices,*args)
            matrices = loss_adjoint(U.conj().T@matrices@U,*args)
    result = {}
    for name,block in zip(('ground_aux','cavity_only'),matrices.reshape(2,d,d,2*cutoff,2*cutoff)):
        overlap = np.einsum('ijij->',block[:,:,:d,:d]).real
        logical = sum(np.trace(block[i,i,:d,:d]).real for i in range(d))
        result[name] = float((overlap+logical)/(d*(d+1)))
    return dict(**result,duration_us=duration,dt_us=dt)


def main():
    records = json.loads((P/'pulses/coherent_h_search.json').read_text())['records']
    scores = []
    for candidate in records:
        s = score(candidate)
        s.update(chi_time=candidate['value'],restart=candidate.get('restart'),
                 noiseless_fidelity=candidate['metrics']['average_gate_fidelity'])
        scores.append(s)
        print(s,flush=True)
    winner = max(scores,key=lambda s:s['cavity_only'])
    pulse = next(r for r in records if r['value']==winner['chi_time'] and r.get('restart')==winner['restart'])
    fine = score(pulse,max_step=.01)
    (P/'results/noise_sweep/local_h_noise_score.json').write_text(
        json.dumps(dict(scores=scores,best_finer_timestep=fine),indent=2)+'\n')


if __name__ == '__main__':
    main()
