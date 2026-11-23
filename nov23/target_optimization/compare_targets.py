"""Fit NOV23 and QAOA at each paired target using fidelity and matched BFGS starts."""
import argparse
import csv
import hashlib
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from compare_transfer import DEFAULT, DEPTHS, DEST as FROZEN, DEVICES, MODELS
from compare_transfer import FixedCost, EvenQAOA, ReferenceSolver, angles, features
from compare_transfer import linked_cubic, load_ref, np, nov_angles, read, star
from compare_transfer import templates, transfer_slice, worker_init, write_json
from production import minimize

STARTS = ('frozen_transfer', 'perturbed_transfer', 'cold', 'forward')
START_SEED = 23112027
MAX_ITERATIONS = 500
GTOL = 1e-7


def make_plan():
    inputs = {name: hashlib.sha256((FROZEN / name).read_bytes()).hexdigest()
              for name in ('manifest.json', 'winners.json', 'scores.csv')}
    prior = read(FROZEN / 'manifest.json')
    assert prior['depths'] == list(DEPTHS) and prior['models'] == list(MODELS)
    plan = dict(test_seeds=prior['test_seeds'], depths=list(DEPTHS), models=list(MODELS),
                references=prior['references'], frozen_path=str(FROZEN), frozen_sha256=inputs,
                objective='exact ground-state infidelity', max_iterations=MAX_ITERATIONS,
                gtol=GTOL, start_seed=START_SEED, starts=list(STARTS), tie_tolerance=1e-10,
                bootstrap_resamples=10000)
    path = HERE / 'manifest.json'
    if path.exists():
        assert plan == read(path), 'Frozen inputs or benchmark settings have changed'
    else:
        write_json(path, plan)
    return plan


def archived_scores():
    columns = ('nov23_fidelity', 'qaoa_fidelity', 'nov23_energy_error_per_spin',
               'qaoa_energy_error_per_spin')
    with (FROZEN / 'scores.csv').open() as stream:
        return {(int(r['N']), int(r['seed']), int(r['L'])): [float(r[k]) for k in columns]
                for r in csv.DictReader(stream)}


def start_vectors(n, seed, depth, params, previous):
    starts = {STARTS[0]: params}
    for index, name in enumerate(STARTS[1:], 1):
        rng = np.random.default_rng([START_SEED, n, seed, depth, index])
        if name == 'forward' and previous is not None:
            cost, beta = rng.normal(0, .20, 2)
            starts[name] = {'nov23': np.r_[previous['nov23'], beta, 0., 0.],
                            'qaoa': np.r_[previous['qaoa'], cost, beta]}
            continue
        sigma = .12 if name == 'perturbed_transfer' else .40
        cost = rng.normal(0, sigma, depth)
        beta = rng.normal(0, sigma, depth)
        nov = np.zeros(4 + 3*depth)
        nov[0] = cost[0]
        nov[4::3] = beta
        qaoa = np.column_stack((cost, beta)).ravel()
        if name == 'perturbed_transfer':
            nov += params['nov23']
            qaoa += params['qaoa']
            np.testing.assert_allclose(nov[4::3] - params['nov23'][4::3],
                                       qaoa[1::2] - params['qaoa'][1::2], atol=1e-14)
        else:
            np.testing.assert_array_equal(nov[4::3], qaoa[1::2])
        starts[name] = dict(nov23=nov, qaoa=qaoa)
    return starts


class Target:
    """Two circuit evaluators on the same even-sector reference."""
    def __init__(self, n, seed, physical, qaoa, nov23, reference_root):
        ref = load_ref(reference_root, n, seed)
        assert int(ref['N']) == n and int(ref['seed']) == seed
        assert bool(ref['gpu_verified']) and bool(ref['valid_peak'])
        self.n, self.seed = n, seed
        self.j = ref['J']
        self.field, self.e0 = float(ref['B']), float(ref['E0'])
        self.scale = np.linalg.norm(self.j) / np.sqrt(n)
        self.xp = physical.xp
        self.ground = self.xp.asarray(ref['gs_even'])
        self.diag = physical.diagonal_for(self.j)
        self.norm_diag = self.diag / self.scale
        self.generators = self.xp.stack((
            self.norm_diag, physical.diagonal_for(templates(self.j)[0] / self.scale),
            physical.diagonal_for(linked_cubic(self.j) / self.scale),
            self.xp.asarray(star(self.j)[0][:qaoa.dim] / self.scale)))
        self.qaoa, self.nov23 = qaoa, nov23

    def frozen(self, depth, schedules):
        config = schedules['config']
        _, r, edge = features(self.j, self.field, config)
        saved = schedules['depths'][str(depth)]
        x = np.asarray(saved['nov23']['x'])
        response = x[transfer_slice(depth)]
        delta = r * np.exp(response[-1] * edge) - config['center']
        gamma = x[0] * (1 + response[0] * delta)
        mixer = nov_angles(x, depth, r, edge, config['center'])[4:]
        mixer[::3] /= -2
        xq = np.asarray(saved['qaoa']['x'])
        theta = angles(xq, depth, np.asarray(1.), r, edge, config['center'])[0]
        return dict(nov23=np.r_[gamma, x[-3:], mixer], qaoa=theta)

    @staticmethod
    def shell_parameters(x):
        theta = x.copy()
        theta[1:4] *= x[0]
        theta[4::3] *= -2
        return theta

    def loss(self, model, x):
        if model == 'nov23':
            theta = self.shell_parameters(x)
            value, grad = self.nov23.evaluate(theta, self.generators, self.ground)
            grad[0] += grad[1:4] @ x[1:4]
            grad[1:4] *= x[0]
            grad[4::3] *= -2
            return value, grad
        value, grad = self.qaoa.evaluate(x[None, :], self.norm_diag, self.ground, True)
        # Pack one loss and its gradient into a single host transfer.
        payload = self.xp.concatenate((value, grad.ravel())).get()
        return float(payload[0]), payload[1:]

    def measure(self, model, x):
        if model == 'nov23':
            loss, energy = self.nov23.evaluate(
                self.shell_parameters(x), self.generators, self.ground, False,
                field=self.field, physical_diag=self.diag)
            fidelity = 1 - loss
        else:
            fidelity, energy = self.qaoa.evaluate(
                x[None, :], self.norm_diag, self.ground, False,
                transverse_field=self.field / self.scale)
            fidelity, energy = float(fidelity[0]), float(energy[0]) * self.scale
        error = (energy - self.e0) / self.n
        assert np.isfinite([fidelity, error]).all()
        assert -1e-9 <= fidelity <= 1 + 1e-9 and error >= -1e-8
        return fidelity, error


def check_frozen(target, params, archived):
    got = [target.measure(model, params[model]) for model in MODELS]
    delta = np.asarray(got).T.ravel() - archived
    np.testing.assert_allclose(delta, 0, atol=2e-8, rtol=0)
    return got, float(np.max(abs(delta)))


def audit_gradient(target, model, x, rng):
    x = x + rng.normal(0, .07, x.size)
    fidelity, _ = target.measure(model, x)
    loss, grad = target.loss(model, x)
    np.testing.assert_allclose(loss, 1-fidelity, atol=2e-9, rtol=0)
    errs = []
    for _ in range(2):
        direction = rng.normal(size=x.size)
        direction /= np.linalg.norm(direction)
        eps = 2e-6
        f1 = target.measure(model, x + eps * direction)[0]
        f2 = target.measure(model, x - eps * direction)[0]
        numerical = (f2 - f1) / (2 * eps)
        analytic = grad @ direction
        np.testing.assert_allclose(analytic, numerical, atol=8e-7, rtol=3e-5)
        errs.append(abs(analytic - numerical))
    return float(max(errs))


def fit(target, model, initial, start_id):
    params = initial.copy()
    best_loss = np.inf
    best_gradient = np.inf
    initial_loss = None
    calls = 0
    start_time = time.monotonic()

    def objective(x):
        nonlocal params, best_loss, best_gradient, initial_loss, calls
        loss, gradient = target.loss(model, x)
        calls += 1
        if initial_loss is None:
            initial_loss = loss
            assert np.isfinite(loss) and np.isfinite(gradient).all()
        if np.isfinite(loss) and np.isfinite(gradient).all() and loss < best_loss:
            best_loss, params = loss, x.copy()
            best_gradient = float(np.linalg.norm(gradient, ord=np.inf))
        return loss, gradient

    result = minimize(objective, initial, method='BFGS', jac=True,
                      options=dict(maxiter=MAX_ITERATIONS, gtol=GTOL))
    assert result.nit <= MAX_ITERATIONS and result.nfev == calls
    return dict(start=start_id, x0=initial.tolist(), x=params.tolist(),
                initial_fidelity=1-float(initial_loss), fidelity=1-float(best_loss),
                iterations=int(result.nit), evaluations=calls, status=int(result.status),
                gradient_inf=best_gradient, elapsed_sec=time.monotonic() - start_time)


def run_group(n, seeds, plan, schedules, records, mode):
    physical = ReferenceSolver(n)
    qaoa = EvenQAOA(n, physical.xp)
    nov23 = FixedCost(qaoa, n)
    for seed in seeds:
        path = HERE / 'cases' / f'N{n}' / f'{seed}.json'
        rows = read(path) if path.exists() else {}
        if mode == 'audit':
            audit_dir = HERE / 'checks'
            audit_path = audit_dir / f'N{n}_{seed}.json'
            if audit_path.exists():
                continue
        elif len(rows) == len(DEPTHS):
            continue
        target = Target(n, seed, physical, qaoa, nov23, Path(plan['references']))
        previous = None
        gradient_errors = []
        for d in DEPTHS:
            key = str(d)
            if mode != 'audit' and key in rows:
                previous = {k: np.array(v['x']) for k, v in rows[key]['winners'].items()}
                continue
            frozen = target.frozen(d, schedules)
            baseline, replay_delta = check_frozen(target, frozen, records[n, seed, d])
            if mode == 'audit':
                rng = np.random.default_rng([START_SEED, n, seed, d])
                starts = start_vectors(n, seed, d, frozen, previous)
                previous = starts['cold']
                for model in MODELS:
                    expected_params = 3*d+4 if model == 'nov23' else 2*d
                    assert all(len(v[model]) == expected_params for v in starts.values())
                    assert len({tuple(v[model]) for v in starts.values()}) == len(STARTS)
                    error = audit_gradient(target, model, frozen[model], rng)
                    gradient_errors.append(dict(depth=d, model=model, error=error,
                                                replay_delta=replay_delta))
                continue
            starts = start_vectors(n, seed, d, frozen, previous)
            results = {model: [] for model in MODELS}
            for start, pair in starts.items():
                for model in MODELS:
                    results[model].append(fit(target, model, pair[model], start))
            winners = {}
            for model, base in zip(MODELS, baseline):
                runs = results[model]
                top = max(r['fidelity'] for r in runs)
                best = next(r for r in runs if top - r['fidelity'] <= 1e-10)
                fidelity, energy = target.measure(model, np.asarray(best['x']))
                assert fidelity >= base[0] - 2e-8
                np.testing.assert_allclose(fidelity, best['fidelity'], atol=2e-8, rtol=0)
                winners[model] = dict(best, fidelity=fidelity, error_per_spin=energy)
            rows[key] = dict(frozen={model: dict(fidelity=vals[0], error_per_spin=vals[1])
                                    for model, vals in zip(MODELS, baseline)},
                             winners=winners, starts=results)
            previous = {k: np.array(v['x']) for k, v in winners.items()}
            write_json(path, rows)
            if mode == 'pilot':
                seconds = sum(r['elapsed_sec'] for rr in results.values() for r in rr)
                print(f'Pilot N={n} seed={seed} L={d} {seconds:.2f}s', flush=True)
        if mode == 'audit':
            write_json(audit_path, gradient_errors)
            print(f'Audit passed N={n} seed={seed}, all depths and both circuits', flush=True)
        else:
            print(f'Finished N={n} seed={seed}', flush=True)


def write_table(path, header, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    temp.replace(path)


def summarize(plan, *, partial):
    fields = ('nov23_fidelity', 'qaoa_fidelity', 'nov23_error_per_spin', 'qaoa_error_per_spin',
              'nov23_fidelity_gain_pp', 'qaoa_fidelity_gain_pp',
              'nov23_error_change_per_spin', 'qaoa_error_change_per_spin')
    raw = []
    grouped = defaultdict(list)
    for ns, seeds in plan['test_seeds'].items():
        n = int(ns)
        for seed in seeds:
            path = HERE / 'cases' / f'N{n}' / f'{seed}.json'
            if not path.exists():
                continue
            for ds, row in read(path).items():
                d = int(ds)
                a, b = (row['winners'][m] for m in MODELS)
                af, bf = (row['frozen'][m] for m in MODELS)
                values = [a['fidelity'], b['fidelity'], a['error_per_spin'], b['error_per_spin'],
                          100*(a['fidelity']-af['fidelity']), 100*(b['fidelity']-bf['fidelity']),
                          a['error_per_spin']-af['error_per_spin'],
                          b['error_per_spin']-bf['error_per_spin']]
                raw.append([n, seed, d, *values, a['start'], b['start']])
                grouped[n, d].append(values)
    summary = []
    for (n, d), values in sorted(grouped.items()):
        count = len(values)
        planned = len(plan['test_seeds'][str(n)])
        matrix = np.asarray(values)
        delta_f = 100 * (matrix[:, 0] - matrix[:, 1])
        delta_e = matrix[:, 2] - matrix[:, 3]
        if count > 1:
            indices = np.random.default_rng([START_SEED, n, d]).integers(
                count, size=(plan['bootstrap_resamples'], count))
            fi, ei = (np.quantile(v[indices].mean(1), [.025, .975]) for v in (delta_f, delta_e))
        else:
            fi = ei = ('', '')
        summary.append([n, d, count, planned, *matrix.mean(0),
                        float(delta_f.mean()), *fi, float(delta_e.mean()), *ei])
    if not partial:
        assert len(summary) == len(plan['test_seeds'])*len(DEPTHS)
        assert all(r[2] == r[3] for r in summary)
    suffix = '_partial' if partial else ''
    write_table(HERE / f'scores{suffix}.csv',
                ['N', 'seed', 'L', *fields, 'nov23_winning_start', 'qaoa_winning_start'], raw)
    write_table(HERE / f'summary{suffix}.csv',
                ['N', 'L', 'cases', 'planned_cases', *fields, 'delta_F_pp', 'delta_F_lo95_pp',
                 'delta_F_hi95_pp', 'delta_energy_per_spin', 'delta_energy_lo95', 'delta_energy_hi95'],
                summary)
    print(f'Saved {len(raw)} paired scores', flush=True)


def run(plan):
    schedules = read(FROZEN / 'winners.json')
    archived = archived_scores()
    tasks = [(int(n), seeds) for n, seeds in plan['test_seeds'].items()]
    expected = {(n, seed, d) for n, seeds in tasks for seed in seeds for d in DEPTHS}
    assert set(archived) == expected
    ctx = get_context('spawn')
    with (ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init,
                              initargs=(DEVICES[0],)) as a,
          ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init,
                              initargs=(DEVICES[1],)) as b):
        pools = (a, b)
        for mode in ('audit', 'pilot', 'full'):
            if mode == 'full':
                groups = [(n, seeds[device::2], device) for n, seeds in tasks for device in range(2)]
            else:
                groups = [(n, seeds[:1], i % 2) for i, (n, seeds) in enumerate(tasks)]
            write_json(HERE / 'status.json', dict(stage=mode, started_at=time.time()))
            jobs = [pools[device].submit(
                run_group, n, seeds, plan, schedules,
                {(n, s, d): archived[n, s, d] for s in seeds for d in DEPTHS}, mode)
                    for n, seeds, device in groups]
            for job in jobs:
                job.result()
            if mode == 'pilot':
                summarize(plan, partial=True)
                seconds = {}
                for n, seeds in tasks:
                    pilot = read(HERE / 'cases' / f'N{n}' / f'{seeds[0]}.json')
                    seconds[n] = sum(r['elapsed_sec'] for row in pilot.values()
                                     for runs in row['starts'].values() for r in runs)
                write_json(HERE / 'pilot_timings.json', seconds)
                print('Pilot per-instance seconds', seconds, flush=True)
    summarize(plan, partial=False)
    write_json(HERE / 'status.json', dict(stage='complete', finished_at=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'launch', 'summarize'))
    stage = parser.parse_args().stage
    if stage == 'launch':
        with (HERE / 'run.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'run'],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                     start_new_session=True)
        print(f'Launched PID {child.pid}, log {HERE / "run.log"}', flush=True)
        return
    if stage == 'summarize':
        summarize(read(HERE / 'manifest.json'), partial=True)
        return
    with (HERE / '.run.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        try:
            run(make_plan())
        except Exception as exc:
            write_json(HERE / 'status.json', dict(stage='failed', error=str(exc)))
            raise


if __name__ == '__main__':
    main()
