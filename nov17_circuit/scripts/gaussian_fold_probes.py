"""Replay Gaussian reference inputs with the actual driven SNAP/H/shell and X/Z readout."""
import argparse
import json

import numpy as np

from ..models.trajectories import simulate
from ..sequence import ORDER, P, W8, cost_phases, load_saved, shell_phases
from .hardware_test import schedule
from .noise_sweep import branches, collect
from .snap_gaussian_pilot import probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold',type=int,choices=(1,3,5),required=True)
    parser.add_argument('--samples-per-probe',type=int,default=48)
    args = parser.parse_args()
    model,x,_,_=next(r for r in load_saved() if r[0].seed==831106000 and r[2]==1)
    n = 24
    rng = np.random.default_rng(172990)
    states = np.array(list(probes(rng,24,n)))
    # Training probes enter where the two cavities would otherwise be in |+++>.
    # Keep tails rather than projecting the physical reference onto a Fock box.
    array = np.repeat(states,args.samples_per_probe,axis=0).T.reshape(n,n,-1)
    logical = [a*n+b for a in range(8) for b in range(8)]
    phase = np.zeros(n*n)
    shell = np.zeros(n*n)
    phase[logical] = cost_phases(model,x)[0][ORDER]
    shell[logical] = shell_phases(x[3:])[ORDER]
    w = np.eye(n)
    w[:8,:8] = W8
    ideal = (np.exp(-1j*shell)[:,None]*np.kron(w,w))@(np.exp(-1j*phase)[:,None]*states.T)
    data = [dict(ideal=state,J=model.J,B=model.b) for state in ideal.T]
    def capture(label,psi):
        if label == 'prepared':
            return
        for i,d in enumerate(data):
            start=i*args.samples_per_probe
            collect(d,label,psi[...,start:start+args.samples_per_probe])

    rows,times,stages=schedule(1,h_repetitions=args.fold)
    end_prep=int(np.argmin(abs(np.cumsum(times)-stages[0]['duration_us'])))+1
    result=simulate(rows[end_prep:],times[end_prep:],None,N=n,samples=array.shape[-1],
                    device=1,seed=173023+args.fold,desired=np.eye(64)[0],
                    physical_inputs=array,output=capture,readout_branches=branches())
    dest=P/'results'/'xz_mitigation'/f'gaussian_fold{args.fold}.npz'
    np.savez_compressed(dest,**{k:np.array([d[k] for d in data]) for k in data[0]},
                        inputs=states,metadata=json.dumps(result))
    print('SAVED',dest,flush=True)


if __name__ == '__main__':
    main()
