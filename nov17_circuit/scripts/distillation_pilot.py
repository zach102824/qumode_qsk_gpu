"""Evaluate virtual distillation and auxiliary heralding from simulated states."""
import json

import numpy as np

from ..models.observables import PAIRS
from ..sequence import P
from .analyze_noise_sweep import observables, summary


def evaluate(path):
    with np.load(path) as data:
        rho = data['rho'].astype(complex)
        n = int(round(np.sqrt(len(rho))))
        logical = np.array([a*n+b for a in range(8) for b in range(8)])
        even = np.array([(a.bit_count()+b.bit_count())%2==0 for a in range(8) for b in range(8)])
        accepted = logical[even]
        target = data['ground_state'][even]
        h = np.r_[[data['J'][i,j] for i,j in PAIRS],-float(data['B'])]
        inputs = {'parity':rho}
        if 'ground_aux_unnormalized_rho' in data:
            inputs['parity_and_aux_ground'] = data['ground_aux_unnormalized_rho'].astype(complex)
    output = {}
    for label,source in inputs.items():
        block = source[np.ix_(accepted,accepted)]
        eig,V = np.linalg.eigh(block)
        assert eig.min()>-1e-7
        eig = np.maximum(eig,0)
        acceptance = eig.sum()
        moments = {}
        for copies in (1,2,3):
            weight = eig**copies
            denom = weight.sum()
            post = (V*(weight/denom))@V.conj().T
            full = np.zeros_like(rho)
            full[np.ix_(accepted,accepted)] = post
            s = summary(observables(full),h)
            moments[str(copies)] = dict(energy=s['energy'],chi=s['chi'],
                                        ground_state_fidelity=float(np.vdot(target,post@target).real),
                                        unconditional_moment=float(denom))
        output[label] = dict(acceptance=float(acceptance), moments=moments,
                             dominant_eigenvalue_conditional=float(eig[-1]/acceptance))
    return output


def main():
    root = P/'results'/'noise_sweep'
    folder = root/'echo'
    folder.mkdir(exist_ok=True)
    cases = {f'{s}x':root/f'L1_{s}.npz' for s in ('1','1.5','2')}
    herald = folder/'nominal_heralding.npz'
    if herald.exists():
        cases['auxiliary_check'] = herald
    doubled = folder/'double_heralding.npz'
    if doubled.exists():
        cases['auxiliary_check_2x'] = doubled
    output = {name:evaluate(path) for name,path in cases.items()}
    (folder/'distillation.json').write_text(json.dumps(output,indent=2)+'\n')
    for name,case in output.items():
        for k,d in case.items():
            print(name,k,round(d['acceptance'],3),
                  [(n,round(v['energy'],4),round(v['ground_state_fidelity'],4),
                    round(v['unconditional_moment'],4)) for n,v in d['moments'].items()])


if __name__ == '__main__':
    main()
