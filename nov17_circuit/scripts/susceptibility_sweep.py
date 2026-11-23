"""Recompile and replay independently optimized N=6, L=1 field checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ..models.observables import PAIRS, moments
from ..models.phase_control import bus_detunings, propagate
from ..models.trajectories import simulate
from ..sequence import ORDER, P, ROOT, W, Model, chi, cost_phases, state
from .analyze_noise_sweep import observables, readout_design
from .hardware_test import schedule
from .noise_sweep import branches, collect

FIELDS = (.05, .10, .20, .30, .40, .50, .65, .80, 1., 1.25, 1.5, 2., 3.)
DEST = P / 'results' / 'susceptibility_sweep'


def phase_fit(record, detunings, phase, iterations, rng, acceptance):
    template = np.array(record['parameters'])
    best = None
    for initial in (template, rng.normal(0, .1, len(template))):
        result = minimize(propagate, initial,
                          args=(record['duration_us'], detunings, True, phase),
                          method='L-BFGS-B', jac=True, bounds=[(-1, 1)]*len(template),
                          options={'maxiter': iterations, 'ftol': 1e-11, 'maxls': 30})
        if best is None or result.fun < best.fun:
            best = result
        if 1-best.fun >= acceptance:
            break
    return best.x, float(1-best.fun)


def checkpoints(seed):
    return ROOT / 'summaries' / 'N6_field_sweep' / 'checkpoints' / f'seed{seed}'


def run_field(seed, b, args, compiled, settings, designs):
    saved = json.loads((checkpoints(seed) / f'b_{b:.2f}.json').read_text())
    fit = next(r for r in saved['selected'] if r['L'] == 1 and r['method'] == 'nov3')
    x = np.array(fit['winner']['x'])
    model = Model(6, seed, b)
    ideal = state(model, x, 1, 'X')
    exact_chi = saved['exact']['chi_sg']
    ideal_chi = chi(W @ ideal)
    np.testing.assert_allclose(ideal_chi, fit['chi_sg'], atol=1e-10)

    rows, durations, stages, bus, shell = compiled
    k = np.array([n.bit_count() for n in range(8)])
    shell_phase = x[3]*k + x[4]*k*(k-1)/2 + x[5]*k*(k-1)*(k-2)/6
    rng = np.random.default_rng(seed + round(b*100))
    bus_x, bus_score = phase_fit(bus, bus_detunings().ravel(), cost_phases(model, x)[0][ORDER],
                                 args.iterations, rng, .98)
    shell_x, shell_score = phase_fit(shell, 2*np.pi*np.arange(8), shell_phase,
                                     args.iterations, rng, .999)
    print(f'COMPILED {seed} b={b:.2f} bus={bus_score:.4f} shell={shell_score:.4f}', flush=True)

    waveform = rows.copy()
    # All slots are defined in hardware_test.schedule. Find their boundaries
    # by locating each cumulative stage time in the concatenated drive grid.
    edges = np.r_[0., np.cumsum(durations)]
    splits = np.r_[0, [np.argmin(abs(edges-t)) for t in np.cumsum([s['duration_us'] for s in stages])]]
    p, q, r, s = splits[1:]
    waveform[p:q,8:] = bus_x.reshape(-1,2)
    waveform[r:s,4:6] = shell_x.reshape(-1,2)
    waveform[r:s,6:8] = shell_x.reshape(-1,2)
    arrays = {}
    vacuum = np.eye(64)[0]
    cases = {}

    for name, repeats, shots, noise in (
        ('coherent', 1, 1, False), ('nominal', 1, args.samples, True),
        ('fold3', 3, args.samples, True),
    ):
        if repeats == 3:
            inserted = np.concatenate((waveform[:r], np.tile(waveform[q:r], (2,1)), waveform[r:]))
            times = np.r_[durations[:r], np.tile(durations[q:r], 2), durations[r:]]
        else:
            inserted, times = waveform, durations
        meta = simulate(inserted, times, None, N=args.cutoff, samples=shots,
                        dt_max=args.dt, seed=seed+round(b*100)*11+repeats, device=1,
                        initial=vacuum, desired=ideal[ORDER], noise=noise, factorized=True,
                        output=lambda label, psi: collect(arrays, label, psi),
                        readout_branches=settings if noise else None)
        c = observables(arrays['rho'])[:len(PAIRS)]
        cases[name] = dict(c=c.tolist(), seconds=meta['seconds'], duration_us=float(times.sum()),
                           ideal_state_fidelity=meta['cavity_only_average_fidelity'])
        if noise:
            for kind, design in designs.items():
                prob = np.array([arrays[f'p{a}{b}'] for a,b in design['settings']])
                mu, cov = moments(prob, design['y'])
                cases[name][kind] = dict(setting_means=np.asarray(mu)[:,:15].tolist(),
                    setting_covariances=np.asarray(cov)[:,:15,:15].tolist(),
                    weights=design['f'].tolist(), settings=design['settings'])
    return dict(seed=seed, b=b, exact_chi=exact_chi, ideal_chi=ideal_chi, x=x.tolist(),
                bus_gate_score=bus_score, shell_gate_score=shell_score,
                samples=args.samples, cutoff=args.cutoff, dt_max_us=args.dt, cases=cases)


def load_compiled():
    rows, times, stages = schedule(1)
    bus_db = json.loads((P/'pulses/all15_phase_search.json').read_text())['records']
    shell_db = json.loads((P/'pulses/shell_phase_search.json').read_text())['records']
    bus = next(r for r in bus_db if r['L']==1 and r['duration_us']==10.)
    shell = max((r for r in shell_db if r['L']==1 and r['layer']==0),
                key=lambda r:r['metrics']['average_gate_fidelity'])
    return rows, times, stages, bus, shell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[831106000])
    parser.add_argument('--fields', type=float, nargs='+', default=FIELDS)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--iterations', type=int, default=260)
    parser.add_argument('--cutoff', type=int, default=24)
    parser.add_argument('--dt', type=float, default=.005)
    parser.add_argument('--output', type=Path, default=DEST)
    args = parser.parse_args()
    compiled = load_compiled()
    with np.load(P/'calibration/compact_ancilla.npz') as data:
        raw, calibrated = readout_design(data['effects'][1])
    settings = branches()
    for seed in args.seeds:
        folder = args.output / f'seed{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        for b in args.fields:
            path = folder / f'b_{b:.2f}.json'
            if path.exists():
                old = json.loads(path.read_text())
                if (old['samples'],old['cutoff'],old['dt_max_us']) == (args.samples,args.cutoff,args.dt):
                    continue
            result = run_field(seed, b, args, compiled, settings, {'raw':raw,'calibrated':calibrated})
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(result, indent=2)+'\n')
            temporary.replace(path)
            print(f'SAVED {path}', flush=True)


if __name__ == '__main__':
    main()
