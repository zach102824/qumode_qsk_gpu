"""Exact-observable projection pilot for the ideal Nov17 global-X symmetry."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..models.observables import PAIRS
from ..sequence import P
from .analyze_noise_sweep import observables, summary


def evaluate(path):
    with np.load(path) as data:
        rho = data['rho'].astype(complex)
        target = data['ideal']
        n = int(round(np.sqrt(len(rho))))
        logical = np.array([a*n+b for a in range(8) for b in range(8)])
        parity = np.array([(-1)**(a.bit_count()+b.bit_count())
                           for a in range(8) for b in range(8)])
        assert np.linalg.norm(target[parity == -1]) < 1e-10
        accepted = logical[parity == 1]
        f = float(rho.diagonal()[accepted].real.sum())
        projected = np.zeros_like(rho)
        projected[np.ix_(accepted,accepted)] = rho[np.ix_(accepted,accepted)]/f
        logical_rho = np.zeros_like(rho)
        survival = float(rho.diagonal()[logical].real.sum())
        logical_rho[np.ix_(logical,logical)] = rho[np.ix_(logical,logical)]/survival
        ground = np.zeros(len(rho),complex)
        ground[logical] = data['ground_state']
        h = np.r_[[data['J'][i,j] for i,j in PAIRS],-float(data['B'])]
    outputs = {}
    for name,matrix in [('unconditional',rho),('logical_only',logical_rho),
                        ('logical_plus_parity',projected)]:
        outputs[name] = {**summary(observables(matrix),h),
                         'ground_state_fidelity':float(np.vdot(ground,matrix@ground).real)}
    return dict(logical_survival=survival,logical_plus_parity_acceptance=f,**outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=P/'results'/'noise_sweep')
    directory = parser.parse_args().directory
    results = {label:evaluate(directory/f'L1_{label}.npz') for label in ('0','1','1.5') if
               (directory/f'L1_{label}.npz').exists()}
    print(json.dumps(results,indent=2))
    (directory/'parity_mitigation.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
