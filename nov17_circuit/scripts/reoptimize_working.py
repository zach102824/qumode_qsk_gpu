"""Recompile and replay the one-layer Nov23 hardware target.

Optimize the local pulses with a mean photon number in the other cavity.
Subtract the exact diagonal storage drift when optimizing the joint SNAP.
Replay the combined schedule with the full photon-number-dependent cross-Kerr.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from ..models import grape
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from ..models.phase_control import gate_metrics, propagate
from ..models.system import working_gate_overrides
from ..sequence import Model, ORDER, P, W

N_PHOTONS = 8
CROSS_REFERENCE = 3.5


def read_json(path):
    return json.loads(path.read_text())


def ideal_state(cost, shell):
    after_bus = np.exp(-1j * cost.ravel()) / N_PHOTONS
    after_hadamard = np.kron(grape.W, grape.W) @ after_bus
    return after_hadamard * np.exp(-1j * (shell[:, None] + shell).ravel())


def local_gate(task):
    name, mode, record, iterations = task
    spec = working_gate_overrides()
    prepare = name == 'prep'
    initial = np.asarray(record['parameters'])
    duration = record['duration_us']
    steps = len(initial) // 4

    def drift(n):
        h0, _ = grape.controls(n)
        k = np.arange(n)
        center = CROSS_REFERENCE / 2 if prepare else CROSS_REFERENCE
        storage = spec[f'Kerr_{mode}_MHz'] * k * (k - 1) / 2
        storage += spec['cross_Kerr_MHz'] * center * k
        return spec[f'chi_local_{mode}_MHz'] * h0 + np.diag(np.tile(storage, 2))

    def objective(x):
        return grape.grape_eval(x, 2*np.pi*duration, steps, 16, drift=drift(16), prepare=prepare)

    grape.check(objective, initial)
    fit = minimize(objective, initial, jac=True, method='L-BFGS-B',
                   bounds=[(-.25,.25),(-.25,.25),(-1,1),(-1,1)]*steps,
                   options={'maxiter': iterations, 'ftol': 1e-12, 'gtol': 1e-7})
    v = grape.grape_eval(fit.x, 2*np.pi*duration, steps, 24, gradient=False,
                         drift=drift(24), prepare=prepare)
    metrics = (
        {'state_fidelity': float(abs(np.vdot(grape.W[:, 0], v[:8, 0]))**2),
         'mean_leakage': float(1-np.linalg.norm(v[:8, 0])**2)}
        if prepare else grape.metrics(v)
    )
    result = {'waveform': fit.x.reshape(-1, 4).tolist(), 'duration_us': duration,
              'metrics': metrics, 'iterations': int(fit.nit)}
    print('Local', name, mode, metrics, flush=True)
    return result


def phase_gate(task):
    name, physical_phase, delta, record, iterations = task
    initial = np.asarray(record['parameters'])
    duration = record['duration_us']

    def objective(x):
        return propagate(x, duration, delta.ravel(), True, physical_phase.ravel())

    fit = minimize(objective, initial, jac=True, method='L-BFGS-B',
                   bounds=[(-1,1)]*len(initial),
                   options={'maxiter': iterations, 'ftol': 1e-12, 'gtol': 1e-7})
    v = propagate(fit.x, duration, delta.ravel())
    metrics = gate_metrics(np.diag(v[:, 0]), np.diag(np.exp(-1j * physical_phase.ravel())))
    print('Phase', name, metrics, flush=True)
    return {'waveform': fit.x.reshape(-1, 2).tolist(), 'duration_us': duration,
            'metrics': metrics, 'iterations': int(fit.nit)}


def combine(prep, hadamard, phase):
    rows, times = [], []
    for records, columns in (
        (prep, ([0,1,4,5], [2,3,6,7])),
        ([phase[0]], ([8,9],)),
        (hadamard, ([0,1,4,5], [2,3,6,7])),
        (phase[1:], ([4,5], [6,7])),
    ):
        steps = len(records[0]['waveform'])
        duration = records[0]['duration_us']
        block = np.zeros((steps, 10))
        for record, ix in zip(records, columns):
            assert len(record['waveform']) == steps and record['duration_us'] == duration
            block[:, ix] = record['waveform']
        rows.extend(block)
        times.extend([duration/steps]*steps)
    return np.asarray(rows), np.asarray(times)


def local_split_model(spec, cutoff):
    """Local drift/control matrices and the joint Kerr energy in radians/us."""
    n = np.arange(cutoff, dtype=float)
    drift, controls = grape.controls(cutoff)
    local = []
    for mode in 'AB':
        energy = spec[f'Kerr_{mode}_MHz'] * n * (n - 1) / 2
        h0 = spec[f'chi_local_{mode}_MHz'] * drift + np.diag(np.tile(energy, 2))
        local.append((2*np.pi*h0, 2*np.pi*controls))
    photons = np.tile(n, 2)
    cross = 2*np.pi*spec['cross_Kerr_MHz'] * np.outer(photons, photons)
    return local, cross


def local_exponential(h0, controls, row, dt, gradient):
    eigenvalues, vectors = eigh(h0 + np.einsum('i,ijk->jk', row, controls))
    adjoint = vectors.conj().T
    u = (vectors * np.exp(-1j * dt * eigenvalues)) @ adjoint
    if not gradient:
        return u, None
    mid = (eigenvalues[:, None] + eigenvalues[None, :]) / 2
    diff = eigenvalues[:, None] - eigenvalues[None, :]
    frechet = -1j*dt*np.exp(-1j*dt*mid) * np.sinc(dt*diff/(2*np.pi))
    return u, vectors @ (frechet * (adjoint @ controls @ vectors)) @ adjoint


def joint_local_eval(x, times, initial, desired, model, substeps, gradient=True):
    """Differentiate the Strang-split cross-Kerr evolution of a cavity pair."""
    local, cross = model
    dim = len(cross)
    v = initial.reshape(dim, dim)
    history = []
    for row, time in zip(x.reshape(-1, 8), times):
        dt = time / substeps
        half = np.exp(-.5j*dt*cross)
        a, da = local_exponential(*local[0], row[:4], dt, gradient)
        b, db = local_exponential(*local[1], row[4:], dt, gradient)
        before = []
        for _ in range(substeps):
            y = half*v
            v = half*(a @ y @ b.T)
            before.append(y)
        history.append((a, b, da, db, before, half))
    if not gradient:
        return v
    target = desired.reshape(dim, dim)
    amp = np.vdot(target, v)
    adj = amp * target
    grad = np.zeros((len(times), 8))
    for k in reversed(range(len(times))):
        a, b, da, db, before, half = history[k]
        for y in reversed(before):
            adj = adj * half.conj()
            grad[k, :4] -= 2*np.einsum('ij,aij->a', adj.conj(), da @ (y @ b.T)).real
            grad[k, 4:] -= 2*np.einsum('ij,aij->a', adj.conj(), (a @ y) @ db.transpose(0,2,1)).real
            adj = half.conj() * (a.conj().T @ adj @ b.conj())
    return float(1-abs(amp)**2), grad.ravel()


def refine_hadamard(bank, name, ideal, spec, iterations):
    from ..models import trajectories

    trajectories.torch.set_num_threads(2)
    cutoff = 16
    prep = bank['prep']
    hadamard = bank['hadamard']
    phase = bank[name]
    rows, times = combine(prep, hadamard, phase)
    start = len(prep[0]['waveform']) + len(phase[0]['waveform'])
    end = start + len(hadamard[0]['waveform'])
    vacuum = np.eye(1, 64, dtype=complex)[0]
    snapshots = []
    trajectories.simulate(rows[:start], times[:start], None, N=cutoff, samples=1,
        dt_max=.005, noise=False, device='cpu', initial=vacuum, desired=ideal,
        parameters=spec, output=lambda _, psi: snapshots.append(psi.cpu().numpy().copy()),
        factorized=True)
    initial = snapshots[0][0, ..., 0].astype(complex).reshape(2*cutoff, 2*cutoff)
    goal = np.zeros((2*cutoff, 2*cutoff), complex)
    goal[:8, :8] = ideal.reshape(8, 8)
    model = local_split_model(spec, cutoff)
    columns = [0,1,4,5,2,3,6,7]
    target = joint_local_eval(rows[end:][::-1, columns].ravel(), -times[end:][::-1],
                              goal, None, model, 1, gradient=False)
    seed = rows[start:end, columns].ravel()

    def objective(x):
        return joint_local_eval(x, times[start:end], initial, target, model, 4)

    grape.check(objective, seed)
    fit = minimize(objective, seed, jac=True, method='L-BFGS-B',
                   bounds=[(-.25,.25),(-.25,.25),(-1,1),(-1,1)]*(seed.size//4),
                   options={'maxiter': iterations, 'ftol': 1e-11, 'gtol': 1e-7})
    print('Refined Hadamards', name, 1-fit.fun, 'iterations', fit.nit, flush=True)
    x = fit.x.reshape(-1, 8)
    return [{'waveform': block.tolist(), 'duration_us': float(times[start:end].sum()),
             'iterations': int(fit.nit), 'training_overlap': float(1-fit.fun)}
            for block in (x[:, :4], x[:, 4:])]


def cases(nov23_path):
    historical_bus = next(r for r in read_json(P/'pulses/all15_phase_search.json')['records']
                          if r['L'] == 1 and r['duration_us'] == 10)
    historical_shell = next(r for r in read_json(P/'pulses/shell_phase_search.json')['records']
                            if r['L'] == 1 and r['duration_us'] == 2)
    nov23 = read_json(nov23_path)
    if nov23['ansatz'] != 'Nov23' or nov23['depth'] != 1:
        raise ValueError('Expected a depth-one Nov23 target')
    instance = nov23['instance']
    model = Model(6, instance['seed'], instance['B'], compute_gs=True)
    np.testing.assert_allclose(model.J, instance['J'])
    return (
        historical_bus, historical_shell,
        {
            'nov23': (instance['seed'], instance['B'],
                      np.asarray(nov23['shared_cost']['joint_snap_phases_rad']),
                      np.asarray(nov23['mixers'][0]['local_snap_phases_rad']),
                      (W @ model.gs)[ORDER], nov23['ideal']['ground_state_fidelity']),
        }
    )


def replay(rows, times, ground, ideal, spec, samples, dt, cutoff, noise, device='cpu', seed=181701):
    from ..models import trajectories

    trajectories.torch.set_num_threads(4)
    vacuum = np.eye(1, 64, dtype=complex)[0]
    statistics = {}

    def output(_, psi):
        branches = psi[:, :, :8, :, :8].permute(0, 1, 3, 2, 4, 5).reshape(8, 64, -1)
        ideal_torch = trajectories.torch.as_tensor(ideal, dtype=psi.dtype, device=psi.device)
        overlap = abs(trajectories.torch.einsum('i,bis->bs', ideal_torch.conj(), branches))**2
        logical = (abs(branches)**2).sum(dim=(0,1))
        values = {'ideal_circuit_fidelity_cavities': overlap.sum(dim=0),
                  'ideal_circuit_fidelity_all_transmons_g': overlap[0],
                  'logical_survival': logical}
        for key, value in values.items():
            statistics[key] = float(value.mean())
            if samples > 1:
                statistics[key+'_standard_error'] = float(value.std()/np.sqrt(samples))

    result = trajectories.simulate(rows, times, None, N=cutoff, samples=samples,
        dt_max=dt, noise=noise, seed=seed, device=device, initial=vacuum,
        desired=ground, parameters=spec, output=output, factorized=True)
    result['ground_state_fidelity_cavities'] = result.pop('cavity_only_average_fidelity')
    result['ground_state_fidelity_cavities_standard_error'] = result.pop('cavity_only_standard_error')
    result['ground_state_fidelity_all_transmons_g'] = result.pop('average_gate_fidelity')
    result['ground_state_fidelity_all_transmons_g_standard_error'] = result.pop('standard_error')
    return {**result, **statistics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--cutoff', type=int, default=24)
    parser.add_argument('--dt', type=float, nargs='+', default=[.005], help='Maximum timestep(s) in µs')
    parser.add_argument('--device', type=int, help='GPU index. Defaults to CPU.')
    parser.add_argument('--local-iterations', type=int, default=600)
    parser.add_argument('--phase-iterations', type=int, default=550)
    parser.add_argument('--refine-from', type=Path, help='Waveform bank to refine against ideal circuit states')
    parser.add_argument('--refine-iterations', type=int, default=350)
    parser.add_argument('--replay-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    waveform_path = args.output / 'waveforms.json'
    device = 'cpu' if args.device is None else args.device
    spec = working_gate_overrides()
    historical_bus, historical_shell, target_cases = cases(args.targets)
    photons = np.arange(N_PHOTONS)
    a, b = np.meshgrid(photons, photons, indexing='ij')
    h_kerr = [2*np.pi*spec[f'Kerr_{m}_MHz']*photons*(photons-1)/2 for m in 'AB']
    cross = 2*np.pi*spec['cross_Kerr_MHz']
    energy = h_kerr[0][:, None] + h_kerr[1][None, :] + cross*a*b
    bus_delta = 2*np.pi*(spec['chi_bus_A_MHz']*a+spec['chi_bus_B_MHz']*b-spec['detuning_bus_MHz'])
    if args.refine_from:
        bank = read_json(args.refine_from)
        for name, (_, _, cost, shell, _, _) in target_cases.items():
            ideal = ideal_state(cost, shell)
            bank[name+'_hadamard'] = refine_hadamard(bank, name, ideal, spec, args.refine_iterations)
        waveform_path.write_text(json.dumps(bank, indent=2)+'\n')
    elif args.replay_only:
        bank = read_json(waveform_path)
    else:
        prep = read_json(P/'pulses/selected_initial_prep.json')
        hadamard = max((r for r in read_json(P/'pulses/coherent_h_search.json')['records']
                        if r['value'] == 48), key=lambda r:r['metrics']['average_gate_fidelity'])
        phase_tasks = {}
        for name, (_, _, cost, shell, _, _) in target_cases.items():
            phase_tasks[name] = [(name+' bus', cost-energy*historical_bus['duration_us'],
                                  bus_delta, historical_bus, args.phase_iterations)]
            phase_tasks[name].extend(
                (name+' shell '+mode,
                 shell-(h_kerr[k]+cross*CROSS_REFERENCE*photons)*historical_shell['duration_us'],
                 2*np.pi*spec[f'chi_local_{mode}_MHz']*photons,
                 historical_shell, args.phase_iterations)
                for k, mode in enumerate('AB')
            )
        with ProcessPoolExecutor(max_workers=10) as pool:
            local = {name: [pool.submit(local_gate, (name, mode, record, args.local_iterations))
                            for mode in 'AB'] for name, record in [('prep',prep), ('hadamard',hadamard)]}
            phases = {name: [pool.submit(phase_gate, t) for t in tasks]
                      for name, tasks in phase_tasks.items()}
            bank = {name: [f.result() for f in futures] for name, futures in {**local, **phases}.items()}
        waveform_path.write_text(json.dumps(bank, indent=2)+'\n')
    for i, dt in enumerate(args.dt):
        filename = f'results_{dt*1000:g}ns.json' if len(args.dt) > 1 else 'results.json'
        result_path = args.output / filename
        results = {}
        for name, (seed, field, cost, shell, ground, ideal_ground_fidelity) in target_cases.items():
            ideal = ideal_state(cost, shell)
            np.testing.assert_allclose(abs(np.vdot(ground, ideal))**2, ideal_ground_fidelity, atol=1e-10)
            rows, times = combine(bank['prep'], bank.get(name+'_hadamard', bank['hadamard']), bank[name])
            case = {'seed': seed, 'B': field, 'duration_us': float(times.sum()),
                    'ideal_ground_state_fidelity': ideal_ground_fidelity}
            results[name] = case
            for label, noise, samples in [('coherent', False, 1), ('noisy', True, args.samples)]:
                case[label] = replay(rows, times, ground, ideal, spec, samples, dt, args.cutoff,
                                     noise, device=device, seed=181701+i)
                result_path.write_text(json.dumps(results, indent=2)+'\n')
                print(name, label, dt, case[label]['ground_state_fidelity_cavities'],
                      case[label]['ideal_circuit_fidelity_cavities'], flush=True)


if __name__ == '__main__':
    main()
