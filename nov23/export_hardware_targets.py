"""Export a six-spin Nov23 circuit as logical phase targets for Xu's device."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_transfer import DEPTHS, DEST, basis, cpu, features, nov_angles
from nov17_circuit.sequence import GROUPS, ORDER, W, shell_phases


def hardware_targets(seed, field, depth, winners):
    if depth not in DEPTHS or not np.isfinite(field) or field <= 0:
        raise ValueError("Use a saved depth from 1 to 8 and a finite positive field")
    model = cpu.Model(6, seed, field, compute_gs=True)
    config = winners['config']
    scale, ratio, log_edge = features(model.J, field, config)
    fit = winners['depths'][str(depth)]['nov23']
    angles = nov_angles(np.asarray(fit['x']), depth, ratio, log_edge, config['center'])
    generators = np.vstack((model.diags[0], basis([model])[0])) / scale
    cost = angles[:4] @ generators

    state = np.zeros(64, dtype=complex)
    state[0] = 1
    state = W @ state
    mixers = []
    for coefficients in angles[4:].reshape(depth, 3):
        shell = shell_phases(coefficients)
        state = (W @ (state * np.exp(-1j * cost))) * np.exp(-1j * shell)
        local_phase = shell[ORDER].reshape(8, 8)[:, 0]
        mixers.append({
            'shell_coefficients_rad': coefficients.tolist(),
            'local_snap_phases_rad': local_phase.tolist(),
        })
        state = W @ state

    return {
        'ansatz': 'Nov23',
        'hardware_spec': 'nov17_circuit/config/xu2020_hardware.json',
        'artifact': 'logical gate targets',
        'instance': {'N': 6, 'seed': seed, 'B': field, 'J': model.J.tolist(), 's_J': float(scale)},
        'depth': depth,
        'encoding_lsb_first': dict(zip(('S1', 'S2'), GROUPS)),
        'initial_state': {'Q3': 'g', 'Q1': 'g', 'S1': 0, 'Q2': 'g', 'S2': 0},
        'initial_preparation_target': '|+>^6',
        'layer_order': ['joint_cost_snap', 'local_hadamards', 'local_shell_snap', 'local_hadamards'],
        'phase_convention': 'exp(-i * phase); joint table indexed by [n_S1][n_S2]',
        'shared_cost': {
            'generators': ['ZZ(J)', 'ZZ(K2)', 'ZZ(K3_linked)', 'ZZZZ(star)'],
            'normalized_generator_angles_rad': angles[:4].tolist(),
            'joint_snap_phases_rad': cost[ORDER].reshape(8, 8).tolist(),
        },
        'mixers': mixers,
        'readout': {
            'X': 'Omit the final local Hadamards and measure Fock numbers',
            'Z': 'Apply the final Hadamards or calibrated Z-readout basis change, then measure Fock numbers',
        },
        'ideal': {
            'energy': float(model.energy(state)),
            'ground_energy': float(model.e0),
            'ground_state_fidelity': float(abs(np.vdot(model.gs, state))**2),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, help='Seed for the standard six-spin SK instance')
    parser.add_argument('--field', type=float, required=True, help='Physical transverse field B')
    parser.add_argument('--depth', type=int, choices=DEPTHS, default=1)
    parser.add_argument('--winners', type=Path, default=DEST / 'winners.json')
    args = parser.parse_args()
    if not np.isfinite(args.field) or args.field <= 0:
        parser.error('--field must be finite and positive')
    winners = json.loads(args.winners.read_text())
    result = hardware_targets(args.seed, args.field, args.depth, winners)
    result['winners_file'] = str(args.winners)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
