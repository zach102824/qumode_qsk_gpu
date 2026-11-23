"""Warm-start shorter coherent H waveforms and select by nominal noisy score."""
import argparse
import json

import numpy as np
from scipy.optimize import minimize

from ..models.grape import W, grape_eval
from ..models.phase_control import gate_metrics
from ..models.system import DEFAULT_CONFIG as CFG
from ..sequence import P
from .local_h_noise_score import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations', type=int, default=160)
    parser.add_argument('--resume', action='store_true', help='Reuse results already in the refinement JSON')
    args = parser.parse_args()
    directory = P/'results'/'noise_sweep'
    records = json.loads((P/'pulses'/'coherent_h_search.json').read_text())['records']
    baseline = max((r for r in records if r['value'] == 48.),
                   key=lambda r: r['metrics']['average_gate_fidelity'])
    base = np.asarray(baseline['parameters']).reshape(-1,4)
    steps = len(base)
    bound = np.tile([CFG['cavity_drive_quadrature_bound_MHz']]*2 +
                    [CFG['transmon_drive_quadrature_bound_MHz']]*2,steps)
    progress = directory/'grape_refinement.json'
    trials = json.loads(progress.read_text()) if args.resume and progress.exists() else []
    for T,penalty in ((48.,0.),(44.,0.),(40.,0.),(36.,0.),(48.,.05),(48.,.15),(46.,.05)):
        if any(r['value']==T and r.get('excited_penalty',0)==penalty for r in trials):
            continue
        if T == 48. and not penalty:
            controls = base.ravel()
            iterations = 0
        else:
            # Continue in duration, keeping the best coherent seed from the
            # previous duration. Optimizer enforces per-quadrature bounds.
            warm = base.ravel() if penalty else np.asarray(trials[-1]['parameters'])
            initial = np.clip(warm*((48. if penalty else T+4.)/T),-bound,bound)
            def objective(u):
                return grape_eval(u,T,steps,16,excited_penalty=penalty)
            fit = minimize(objective,initial,jac=True,
                           method='L-BFGS-B',bounds=list(zip(-bound,bound)),
                           options={'maxiter':args.iterations,'ftol':1e-11})
            controls,iterations = fit.x,int(fit.nit)
        record = dict(value=T, duration_us=T/(2*np.pi),
                      parameters=controls.tolist(),steps=steps,excited_penalty=penalty)
        v = grape_eval(controls,T,steps,24,gradient=False)
        record['metrics'] = gate_metrics(v[:8],W)
        noisy = score(record,max_step=.04)
        trials.append(dict(**record,noisy=noisy,iterations=iterations))
        print(T,record['metrics']['average_gate_fidelity'],noisy,flush=True)
        (directory/'grape_refinement.json').write_text(json.dumps(trials,indent=2)+'\n')
    best = max(trials,key=lambda r:r['noisy']['cavity_only'])
    for r in (trials[0],best):
        r['noisy_refined'] = score(r,max_step=.01)
        print('refined',r['value'],r['noisy_refined'],flush=True)
    (directory/'grape_refinement.json').write_text(json.dumps(trials,indent=2)+'\n')
    (directory/'grape_candidate.json').write_text(json.dumps(best,indent=2)+'\n')


if __name__ == '__main__':
    main()
