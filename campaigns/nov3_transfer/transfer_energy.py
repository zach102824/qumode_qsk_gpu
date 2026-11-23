"""Score absolute energy errors for the paired frozen transfer schedules."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from multiprocessing import get_context

from qaoa_matched import EvenQAOA, angles, prepare_sample, valid_cases
from production import (
    DEFAULT, DEPTHS, DEVICES, SIZES, atomic_npz, cpu, distributed, load_ref,
    np, runtime, score_file, worker_init, write_json,
)
from production_reference import ReferenceSolver


def audit():
    model = cpu.Model(6, 7422, .52, compute_gs=True)
    theta = np.random.default_rng(579).normal(0, .3, 6)
    expected, _, state = cpu.qaoa_energy_grad(model, theta, 3)
    dim = 32
    for xp in (np, runtime.xp()):
        sim = EvenQAOA(6, xp)
        fidelity, energy = sim.evaluate(
            theta[None], xp.asarray(model.diags[0][:dim]),
            xp.asarray(np.sqrt(2) * model.gs.real[:dim]), False, transverse_field=model.b)
        np.testing.assert_allclose(float(energy[0]), expected, atol=1e-12)
        np.testing.assert_allclose(float(fidelity[0]), abs(np.vdot(model.gs, state)) ** 2, atol=1e-12)


def score(source, matched, out, n, cases, config, fits):
    solver = ReferenceSolver(n)
    xp = solver.xp
    sim = EvenQAOA(n, xp)
    for i, (cohort, seed) in enumerate(cases):
        output = out / 'scores' / f'N{n}' / f'{seed}.npz'
        if output.exists():
            continue
        ref = load_ref(source, n, seed)
        diag, ground, cov = prepare_sample(solver, ref, config)
        with np.load(matched / 'scores' / f'N{n}' / f'{seed}.npz', allow_pickle=False) as q:
            saved = q['fidelity'][:, 0]
        with np.load(score_file(source, cohort, n, seed), allow_pickle=False) as v:
            nov3 = n * v['error_per_spin'].reshape(len(DEPTHS), 2)[:, 0]
        values = []
        fidelity = []
        for depth in DEPTHS:
            x = np.asarray(fits[str(depth)]['x'])
            theta = angles(x, depth, *cov, config['center'])[0]
            f, energy = sim.evaluate(theta[None], diag, ground, False, transverse_field=float(ref['B']))
            values.append(energy)
            fidelity.append(f)
        np.testing.assert_allclose(xp.asnumpy(xp.concatenate(fidelity)), saved, atol=1e-9, rtol=1e-9)
        qaoa = xp.asnumpy(xp.concatenate(values)) - float(ref['E0'])
        if not np.isfinite(qaoa).all() or min(qaoa.min(), nov3.min()) < -1e-7:
            raise ArithmeticError(f'Invalid energy error at N={n}, seed={seed}')
        atomic_npz(output, errors=np.column_stack((nov3, qaoa)))
        if (i + 1) % 100 == 0:
            print(f'N={n} scored {i+1}/{len(cases)} on GPU {runtime.xp().cuda.Device().id}', flush=True)
    runtime.free_memory_pool()


def summarize(out, n, cases):
    errors = []
    for _, seed in cases:
        with np.load(out / 'scores' / f'N{n}' / f'{seed}.npz', allow_pickle=False) as record:
            errors.append(record['errors'])
    values = np.stack(errors)
    paired = values[:, :, 0] - values[:, :, 1]
    rng = np.random.default_rng(873242 + n)
    draws = rng.integers(len(cases), size=(4000, len(cases)))
    return [[n, depth, len(cases), *values[:, i].mean(axis=0),
             *values[:, i].std(axis=0, ddof=1) / np.sqrt(len(cases)),
             paired[:, i].mean(), *np.quantile(paired[:, i][draws].mean(axis=1), [.025, .975])]
            for i, depth in enumerate(DEPTHS)]


def publish(path, rows):
    with path.with_suffix('.tmp').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N', 'L', 'valid', 'nov3_abs_error', 'qaoa_abs_error',
                         'nov3_sem', 'qaoa_sem', 'nov3_minus_qaoa', 'lower95', 'upper95'])
        writer.writerows(rows)
    path.with_suffix('.tmp').replace(path)


def main():
    source = DEFAULT
    matched = DEFAULT.parent / 'qaoa_matched_transfer'
    out = matched / 'transfer_energy'
    out.mkdir(exist_ok=True)
    with (out / 'lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        plan = json.loads((source / 'manifest.json').read_text())
        for n, seeds in json.loads((source / 'top_up_seeds.json').read_text()).items():
            plan['cohorts'][n]['top_up'] = seeds
        config = json.loads((matched / 'config.json').read_text())
        fits = json.loads((matched / 'transfer.json').read_text())
        rows = []
        with (
            ProcessPoolExecutor(1, mp_context=get_context('spawn'), initializer=worker_init,
                                initargs=(DEVICES[0],)) as first,
            ProcessPoolExecutor(1, mp_context=get_context('spawn'), initializer=worker_init,
                                initargs=(DEVICES[1],)) as second,
        ):
            pools = (first, second)
            distributed(pools, audit, [(), ()])
            print('Energy and overlap audits passed on both GPUs', flush=True)
            for n in SIZES:
                cases = valid_cases(source, n, plan)
                write_json(out / 'status.json', dict(stage='score', N=n))
                distributed(pools, score, [
                    (source, matched, out, n, cases[i::2], config, fits) for i in range(2)
                ])
                rows.extend(summarize(out, n, cases))
                publish(out / 'pooled.csv', rows)
                print(f'Completed N={n}, {len(cases)} paired cases', flush=True)
        write_json(out / 'status.json', dict(stage='complete'))


if __name__ == '__main__':
    main()
