"""Compile and compare local H waveforms with and without ideal transmon echoes."""
import argparse
import json

import numpy as np
from scipy.optimize import minimize

from ..models.grape import W, check, grape_eval
from ..models.phase_control import gate_metrics
from ..models.system import DEFAULT_CONFIG as CFG
from ..sequence import P
from .local_h_noise_score import score


def optimize(record, echoes, iterations, warm=None):
    x = np.array(record['parameters'] if warm is None else warm)
    n = len(x)//4
    bound = np.tile([CFG['cavity_drive_quadrature_bound_MHz']]*2 +
                    [CFG['transmon_drive_quadrature_bound_MHz']]*2,n)
    def objective(u):
        cases = [grape_eval(u,record['value'],n,16,detuning_over_chi=d,
                            echo_after=echoes) for d in (-.10,0.,.10)]
        return sum(v for v,g in cases)/len(cases),sum(g for v,g in cases)/len(cases)
    result = minimize(objective,x,jac=True,method='L-BFGS-B',
                      bounds=list(zip(-bound,bound)),options={'maxiter':iterations})
    return {**record,'parameters':result.x.tolist(),'iterations':int(result.nit),
            'echo_after_bins':list(echoes),'train_loss':float(result.fun)}


def assess(record):
    x = np.array(record['parameters'])
    echoes = record.get('echo_after_bins',[])
    stat = []
    for offset in (0.,-.075,.075):
        v = grape_eval(x,record['value'],len(x)//4,24,gradient=False,
                       detuning_over_chi=offset,echo_after=echoes)
        noisy = score(record,detuning_MHz=offset,max_step=.04)
        stat.append(dict(detuning_MHz=offset,coherent=gate_metrics(v[:8],W),noisy=noisy))
    return stat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations',type=int,default=160)
    args = parser.parse_args()
    output = P/'results'/'noise_sweep'/'echo'
    output.mkdir(parents=True,exist_ok=True)
    r = json.loads((P/'results'/'noise_sweep'/'grape_refinement.json').read_text())[0]
    base = {k:r[k] for k in ('parameters','value','duration_us','steps')}
    pair = (base['steps']//2,base['steps'])
    check(lambda u:grape_eval(u,2.,4,9,detuning_over_chi=.10,echo_after=(2,4)),
          np.random.default_rng(1726).normal(0,.1,16))
    report = {}
    for name in ('baseline','bare_echo','recompiled_echo','drift_robust_no_echo'):
        if name == 'baseline':
            candidate = base
        elif name == 'bare_echo':
            candidate = {**base,'echo_after_bins':list(pair)}
        elif name == 'recompiled_echo':
            # With an ideal inversion, reversing the local X/Y control frame in
            # the second half is a useful starting point for recompilation.
            warm = np.array(base['parameters']).reshape(-1,4)
            warm[pair[0]:,3] *= -1
            candidate = optimize(base,pair,args.iterations,warm.ravel())
        else:
            candidate = optimize(base,(),args.iterations)
        stat = assess(candidate)
        report[name] = {'pulse':candidate,'scores':stat}
        (output/'local_echo_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
        print(name,[(s['detuning_MHz'],s['coherent']['average_gate_fidelity'],
                    s['noisy']['cavity_only']) for s in stat],flush=True)


if __name__ == '__main__':
    main()
