"""Evaluate an ideal auxiliary-ground flag together with the logical symmetry."""
import argparse
import json

import numpy as np

from ..models.trajectories import simulate
from ..sequence import ORDER, P, W, load_saved
from .hardware_test import schedule
from .noise_sweep import collect, rates


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scale',type=float,choices=(1.,2.),default=1.)
    args=parser.parse_args()
    m,_,_,_ = next(r for r in load_saved() if r[0].seed == 831106000 and r[2] == 1)
    m.compute_gs_fullspace()
    rows,times,_ = schedule(1)
    data = {'ground_state':(W@m.gs)[ORDER],'J':m.J,'B':m.b}
    def capture(key,psi):
        collect(data,key,psi)
        n = psi.shape[2]
        a = psi[0,0,:,0,:,:].reshape(n*n,-1)
        data['ground_aux_unnormalized_rho'] = (a@a.mH/psi.shape[-1]).cpu().numpy()
    result = simulate(rows,times,None,N=24,samples=1024,device=1,
                      seed=171822 if args.scale==1 else 171824,parameters=rates(args.scale),
                      initial=np.eye(64)[0],desired=data['ground_state'],
                      output=capture)
    data['metadata'] = json.dumps({**result,'noise_scale':args.scale})
    output = P/'results'/'noise_sweep'/'echo'
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/('nominal_heralding.npz' if args.scale==1 else 'double_heralding.npz'),**data)
    print('Saved unconditional and auxiliary-ground density matrices.',flush=True)


if __name__ == '__main__':
    main()
