"""Save GPU-1 preparation ensembles for full-input X/Y readout analysis."""
import argparse
import json

import numpy as np

from ..models.trajectories import simulate
from ..sequence import ORDER, P, load_saved, state
from .hardware_test import schedule
from .noise_sweep import rates
from .xy_readout_compile import DIR


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold3',action='store_true')
    args=parser.parse_args()
    DIR.mkdir(exist_ok=True)
    m,x,_,_=next(r for r in load_saved() if r[0].seed==831106000 and r[2]==1)
    desired=state(m,x,1,'X')[ORDER]
    rows,times,_=schedule(1,h_repetitions=3 if args.fold3 else 1)
    for scale in ((1,) if args.fold3 else (1,2)):
        capture={}
        result=simulate(rows,times,None,N=24,samples=1024,device=1,
                        seed=171820 if args.fold3 else {1:171822,2:171824}[scale],parameters=rates(scale),
                        initial=np.eye(64)[0],desired=desired,
                        output=lambda name,psi:capture.update(psi=psi.cpu().numpy()))
        np.savez(DIR/f'prepared_{"fold3" if args.fold3 else scale}.npz',**capture,metadata=json.dumps(result),J=m.J,B=m.b)
        print('SAVED',scale,result['cavity_only_average_fidelity'],flush=True)


if __name__=='__main__':
    main()
