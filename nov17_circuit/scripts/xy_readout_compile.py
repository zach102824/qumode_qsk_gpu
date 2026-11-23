"""Compile and validate selected-bit Y readout for an eight-level cavity."""
import argparse
import json
import time

import numpy as np
from scipy.optimize import minimize

from ..models.grape import check, grape_eval
from ..models.readout_effects import effects
from ..models.system import DEFAULT_CONFIG as CFG
from ..sequence import P

DIR = P/'results'/'xy_readout'
MASKS = (1,2,4,3,5,6)


def basis(mask):
    # Original Y is physical -Y in the W-transformed native-X output frame.
    # (H S)^dagger Z (H S) = -Y. Unselected bits retain native Z detection.
    rotate = np.array([[1,1j],[1,-1j]])/np.sqrt(2)
    return fold_basis(mask,rotate)


def fold_basis(mask,rotate):
    result = np.ones((1,1))
    for bit in (2,1,0):
        result = np.kron(result,rotate if mask&(1<<bit) else np.eye(2))
    return result


def response_metrics(E,U):
    q = np.diagonal(U[None,:,:]@E@U.conj().T[None,:,:],axis1=1,axis2=2).real
    z = 1-2*(np.arange(8)[:,None]>>np.arange(3)&1)
    triple = z.prod(axis=1)
    O = U.conj().T@np.diag(triple)@U
    M = np.einsum('o,oij->ij',np.r_[triple,0],E)
    attenuation = np.trace(O@M).real/8
    return dict(correct_label=float(np.trace(q[:8])/8),
                worst_label=float(np.diag(q[:8]).min()),mean_leakage=float(q[8].mean()),
                parity_gain=float(attenuation),parity_bias=float(np.trace(M).real/8),
                parity_residual=float(np.linalg.norm(M-attenuation*O,'fro')/np.sqrt(8)))


def compile_pulse(mask,T,steps,seed,start,iterations, parity_only=False):
    rng = np.random.default_rng(seed)
    U = basis(mask)
    bound = np.tile([CFG['cavity_drive_quadrature_bound_MHz']]*2+
                    [CFG['transmon_drive_quadrature_bound_MHz']]*2,steps)
    x = np.asarray(start).flatten() if start is not None else rng.normal(0,.16,steps*4)
    x = np.clip(x,-bound,bound)
    def objective(v):
        return grape_eval(v,T,steps,16,measurement=not parity_only,target_basis=U,parity_measurement=parity_only)
    begin=time.monotonic()
    fit=minimize(objective,x,jac=True,method='L-BFGS-B',bounds=list(zip(-bound,bound)),
                 options={'maxiter':iterations,'ftol':1e-11})
    r=dict(mask=mask,value=T,steps=steps,parameters=fit.x.tolist(),
           duration_us=float(T/(2*np.pi)),iterations=int(fit.nit),
           optimize_seconds=time.monotonic()-begin,seed=seed,parity_only=parity_only)
    for label,scale in [('coherent',0),('nominal',1),('double',2)]:
        E,_=effects(r,N=24,T1=CFG['T1_cavity_A_us']/scale if scale else None,
                    ancilla_noise=bool(scale),ancilla_T1=CFG['T1_local_A_us']/max(scale,1),
                    ancilla_T2=CFG['T2_local_A_us']/max(scale,1))
        r[label]=response_metrics(E,U)
    return r


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations',type=int,default=400)
    parser.add_argument('--masks',type=int,nargs='+',default=MASKS)
    parser.add_argument('--times',type=float,nargs='+',default=[48.])
    parser.add_argument('--parity-only',action='store_true')
    args=parser.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    base=json.loads((P/'pulses/readout.json').read_text())
    steps=len(base['parameters'])//4
    check(lambda x:grape_eval(x,2.,4,9,measurement=True,target_basis=basis(3)),
          np.random.default_rng(72).normal(0,.1,16))
    if args.parity_only:
        check(lambda x:grape_eval(x,2.,4,9,target_basis=basis(3),parity_measurement=True),
              np.random.default_rng(72).normal(0,.1,16))
    prefix='parity' if args.parity_only else 'mask'
    for T in args.times:
        for mask in args.masks:
            candidates=[]
            for i,start in enumerate((base['parameters'],None)):
                r=compile_pulse(mask,T,steps,731110+mask*7+i,start,args.iterations,args.parity_only)
                candidates.append(r)
                print(mask,T,i,r['coherent']['correct_label'],r['nominal']['correct_label'],
                      r['nominal']['parity_gain'],r['optimize_seconds'],flush=True)
                (DIR/f'{prefix}{mask}_T{T:g}.json').write_text(json.dumps(candidates,indent=2)+'\n')


if __name__=='__main__':
    main()
