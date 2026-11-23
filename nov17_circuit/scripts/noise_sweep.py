"""GPU replay of Nov17 preparation and four synchronized readout branches."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..models.system import DEFAULT_CONFIG
from ..models.trajectories import simulate
from ..sequence import ORDER, P, W, load_saved, state
from .hardware_test import local_controls, schedule


def rates(scale, enabled=('cavity','local','bus')):
    result = {}
    for key, value in DEFAULT_CONFIG.items():
        if key.startswith(('T1_', 'T2_')):
            family = next(part for part in ('cavity','local','bus') if part in key)
            strength = scale if family in enabled else 0.
            result[key] = value / strength if strength else np.inf
        elif key.endswith('_dephasing_per_us'):
            result[key] = scale * value if 'cavity' in enabled else 0.
    return result


def branches():
    record = json.loads((P / 'pulses/readout.json').read_text())
    record['duration_us'] = record['value'] / (2 * np.pi)
    rows, times = local_controls(record)
    result = {}
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        waveform = rows.copy()
        if not a:
            waveform[:, [0, 1, 4, 5]] = 0
        if not b:
            waveform[:, [2, 3, 6, 7]] = 0
        result[f'{a}{b}'] = waveform, times
    return result


def collect(arrays, label, psi):
    """Trace auxiliary indices. Preserve cavity leakage and joint outcomes."""
    n = psi.shape[2]
    if label == 'prepared':
        vectors = psi.permute(2, 4, 0, 1, 3, 5).reshape(n*n, -1)
        rho = vectors @ vectors.mH / psi.shape[-1]
        arrays['rho'] = rho.cpu().numpy()
        arrays['aux_populations'] = (psi.abs().square().sum(dim=(2, 4, 5))
                                     / psi.shape[-1]).cpu().numpy()
        return
    populations = psi.abs().square().sum(dim=(0, 1, 3, 5)).cpu().numpy()
    populations /= populations.sum()
    outcome = np.minimum(np.arange(n), 8)
    pair_index = 9*outcome[:, None] + outcome[None, :]
    arrays['p' + label] = np.bincount(pair_index.ravel(),
                                      weights=populations.ravel(), minlength=81)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--samples', type=int, default=1024)
    parser.add_argument('--cutoff', type=int, default=24)
    parser.add_argument('--dt', type=float, default=.005)
    parser.add_argument('--l', type=int, choices=[1, 2], default=1)
    parser.add_argument('--output', type=Path, default=P / 'results' / 'noise_sweep')
    parser.add_argument('--cases', nargs='+', default=['0', '.25', '.5', '1', '1.5', '2', 'cavity', 'transmon'])
    parser.add_argument('--seed', type=int, default=171819)
    parser.add_argument('--h-pulse', type=Path, help='Replacement coherent local H JSON record')
    parser.add_argument('--local-detuning-MHz', type=float, default=0.)
    parser.add_argument('--skip-readout', action='store_true')
    parser.add_argument('--h-repetitions',type=int,choices=(1,3,5),default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model, x, _, _ = next(r for r in load_saved() if r[0].seed == 831106000 and r[2] == args.l)
    model.compute_gs_fullspace()
    ideal = state(model, x, args.l, 'X')[ORDER]
    gs = (W @ model.gs)[ORDER]
    vacuum = np.zeros(64, complex)
    vacuum[0] = 1
    pulse = json.loads(args.h_pulse.read_text()) if args.h_pulse else None
    rows, durations, _ = schedule(args.l,local_record=pulse,h_repetitions=args.h_repetitions)
    families = {'cavity': ('cavity',), 'transmon': ('local','bus'),
                'local': ('local',), 'bus': ('bus',)}
    for index, case in enumerate(args.cases):
        ablation = case in families
        scale = 1. if ablation else float(case)
        if not np.isfinite(scale) or scale < 0:
            raise ValueError('Noise scale must be finite and nonnegative.')
        name = case if ablation else f'{scale:g}'
        arrays = {'ideal': ideal, 'ground_state': gs, 'J': model.J, 'B': model.b}
        readout = branches() if not args.skip_readout and not ablation and scale in (1., 1.5, 2.) else None
        overrides=rates(scale, families.get(case, ('cavity','local','bus'))) if scale else {}
        if args.local_detuning_MHz:
            for j in ('A','B'):
                key=f'detuning_local_{j}_MHz'
                overrides[key]=DEFAULT_CONFIG[key]+args.local_detuning_MHz
        result = simulate(rows, durations, None, N=args.cutoff,
                          samples=args.samples if scale else 1, dt_max=args.dt,
                          device=args.device, initial=vacuum, desired=gs,
                          seed=args.seed + index, noise=bool(scale),
                          parameters=overrides,
                          output=lambda label, psi: collect(arrays, label, psi),
                          readout_branches=readout)
        arrays['metadata'] = json.dumps(dict(case=name, scale=scale, L=args.l,
                                             prep_duration_us=float(durations.sum()), h_repetitions=args.h_repetitions,
                                             local_detuning_MHz=args.local_detuning_MHz,
                                             local_h_duration_us=pulse['duration_us'] if pulse else 48/(2*np.pi),
                                             **{k: result[k] for k in ('samples','dt_max_us',
                                                                      'cutoff','seed','device',
                                                                      'jump_counts','standard_error',
                                                                      'cavity_only_standard_error')}))
        path = args.output / f'L{args.l}_{name}.npz'
        np.savez_compressed(path, **arrays)
        print('SAVED', str(path), result['cavity_only_average_fidelity'], flush=True)


if __name__ == '__main__':
    main()
