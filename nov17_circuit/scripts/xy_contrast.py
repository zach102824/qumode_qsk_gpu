"""Controlled contrast calibration benchmark for the 17-setting symmetry observable."""
import json

import numpy as np

from ..models.observables import LOCAL, PAIRS
from ..models.readout_effects import assignment, effects
from ..models.system import DEFAULT_CONFIG as CFG
from ..sequence import W8
from .xy_readout_compile import DIR, basis
from .xy_readout_forecast import choose_pulses, draw, native_scores, settings
from .xz_fold_analysis import verified_scores


def scores(J,B,scale):
    bank={}
    for mask,r in choose_pulses().items():
        bank[mask]=effects(r,N=24,T1=CFG['T1_cavity_A_us']/scale,ancilla_noise=True,
                           ancilla_T1=CFG['T1_local_A_us']/scale,
                           ancilla_T2=CFG['T2_local_A_us']/scale)[0]
    u={k:W8 if k=='Z' else np.eye(8) if k=='X' else basis(k) for k in bank}
    factors={}
    def observable(key,mask):
        label=(key,mask)
        if label in factors:
            return factors[label]
        signs=np.array([(-1.)**((i&mask).bit_count()) for i in range(8)])
        O=u[key].conj().T@np.diag(signs)@u[key]
        signs=np.r_[signs,0.]
        M=np.einsum('o,oij->ij',signs,bank[key])
        gain=np.trace(O@M).real/8
        offset=np.trace(M).real/8
        factors[label]=np.r_[(signs[:8]-offset)/gain,0.]
        return factors[label]
    result=native_scores(J,B)
    result[0]=2*verified_scores(bank['X'])
    result[0,:,0]*=-B
    zz=np.zeros((9,9))
    valid=np.r_[np.ones(8),0.]
    for i,j in PAIRS:
        a,p=LOCAL[i]
        b,q=LOCAL[j]
        if a==b:
            w=observable('Z',(1<<p)|(1<<q))
            w=np.outer(w,valid) if a==0 else np.outer(valid,w)
        else:
            by_cavity={a:p,b:q}
            w=np.outer(observable('Z',1<<by_cavity[0]),observable('Z',1<<by_cavity[1]))
        zz+=J[i,j]*w
    result[1,:,0]=zz.ravel()
    for k,((i,j),(a,b)) in enumerate(zip(PAIRS,settings()[2:]),start=2):
        result[k,:,0]=-J[i,j]*np.outer(observable(a,7),observable(b,7)).ravel()
    return result


def main():
    forecasts={}
    jobs=[('prepared_1',1),('prepared_2',2),('prepared_fold3',1)]
    data={}
    for name,scale in jobs:
        path=DIR/f'outcome_{name}_q8.npz'
        if not path.exists():
            continue
        with np.load(DIR/f'{name}.npz') as source:
            J,B=source['J'],float(source['B'])
        with np.load(path) as d:
            gains=scores(J,B,scale)
            # Keep denom/numerator native measurement calibration fixed. Vary
            # the strength of the modeled-pulse response correction on the
            # rotated terms, with candidate strengths specified beforehand.
            only_native=d['raw'].copy()
            only_native[0]=gains[0]
            full={'native_only':only_native,'contrast_half':(only_native+gains)/2,
                  'contrast_full':gains}
            data[name]=(d['p'],full)
        p,full=data[name]
        forecasts[name]={k:draw([p],[v],[1.],8192) for k,v in full.items()}
    for high,weights in [('prepared_2',(2.,-1.)),('prepared_fold3',(1.5,-.5))]:
        if high not in data or 'prepared_1' not in data:
            continue
        a,b=data['prepared_1'],data[high]
        forecasts[high+'_extrapolation']={k:draw([a[0],b[0]],[a[1][k],b[1][k]],weights,8192)
                                          for k in a[1]}
        scale=44.46760839/29.18873385 if high=='prepared_fold3' else 1.
        detector=assignment(np.eye(9),.01)
        shifted=[(detector@p.reshape(17,9,9)@detector.T).reshape(17,81)
                 for p in (a[0],b[0])]
        forecasts[high+'_sensitivity']={
            'equal_time':draw([a[0],b[0]],[a[1]['contrast_full'],b[1]['contrast_full']],
                              weights,8192,[1.,scale]),
            'unmodeled_assignment':draw(shifted,[a[1]['contrast_full'],b[1]['contrast_full']],
                                        weights,8192),
        }
    (DIR/'contrast_forecast.json').write_text(json.dumps(forecasts,indent=2)+'\n')
    for case,models in forecasts.items():
        print(case,[(k,round(v['mean_energy'],4),round(v['rmse'],4)) for k,v in models.items()],flush=True)


if __name__ == '__main__':
    main()
