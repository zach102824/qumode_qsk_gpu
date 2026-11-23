"""Compare inter-block transmon resets with the nominal Nov17 pulse replay."""
import argparse
import json

import numpy as np

from ..models.observables import PAIRS
from ..models.trajectories import simulate
from ..sequence import ORDER, P, W, load_saved
from .analyze_noise_sweep import observables, summary
from .hardware_test import schedule
from .noise_sweep import collect


def with_resets(rows, times, stages, delay):
    """Insert a noisy idle before each instantaneous, unconditional reset."""
    end_times = np.cumsum(times)
    edges = [int(np.argmin(abs(end_times - t))) + 1
             for t in np.cumsum([s['duration_us'] for s in stages])]
    np.testing.assert_allclose(end_times[np.array(edges) - 1],
                               np.cumsum([s['duration_us'] for s in stages]))
    chunks, durations, resets = [], [], {}
    start = count = 0
    for end, axes in zip(edges, ((1, 3), (0,), (1, 3), ())):
        chunks.append(rows[start:end])
        durations.append(times[start:end])
        count += end - start
        if axes:
            if delay:
                chunks.append(np.zeros((1, rows.shape[1])))
                durations.append(np.array([delay]))
                count += 1
            resets[count - 1] = axes
        start = end
    return np.concatenate(chunks), np.concatenate(durations), resets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--samples', type=int, default=1024)
    args = parser.parse_args()
    model, _, _, _ = next(r for r in load_saved() if r[0].seed == 831106000 and r[2] == 1)
    model.compute_gs_fullspace()
    target = (W @ model.gs)[ORDER]
    initial = np.eye(64)[0]
    h = np.r_[[model.J[i,j] for i,j in PAIRS],-model.b]
    rows, times, stages = schedule(1)
    directory = P/'results'/'noise_sweep'
    with np.load(directory/'L1_1.npz') as saved:
        info = json.loads(str(saved['metadata']))
        pop = saved['aux_populations']
        logical = [a*info['cutoff']+b for a in range(8) for b in range(8)]
        rho = saved['rho']
        cases = [dict(**info,
                      **summary(observables(rho),h),
                      cavity_ground_fidelity=float(np.vdot(target,rho[np.ix_(logical,logical)] @ target).real),
                      all_aux_ground=float(pop[0,0,0]))]
        cases[0]['case'] = 'baseline_from_sweep'
    for i,delay in enumerate((0.,.25)):
        controls, durations, resets = with_resets(rows,times,stages,delay)
        data = {}
        result = simulate(controls,durations,None,samples=args.samples,device=args.device,
                          initial=initial,desired=target,resets=resets,seed=172020+i,
                          output=lambda label,psi: collect(data,label,psi))
        cases.append(dict(case='ideal_reset', idle_per_reset_us=delay,
                          prep_duration_us=float(durations.sum()),
                          samples=result['samples'], device=result['device'], seed=result['seed'],
                          cavity_ground_fidelity=result['cavity_only_average_fidelity'],
                          cavity_only_standard_error=result['cavity_only_standard_error'],
                          all_aux_ground=float(data['aux_populations'][0,0,0]),
                          **summary(observables(data['rho']),h)))
        print(cases[-1],flush=True)
        (directory/'reset_pilot.json').write_text(json.dumps(cases,indent=2)+'\n')


if __name__ == '__main__':
    main()
